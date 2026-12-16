# Dense/MoE worker backend wrapping a local `Relay` for single-GPU cluster workers.
# Fetched KV caches arrive as zero-copy views into the worker's NIXL transfer buffer and stay
# pinned until `Relay` finishes mapping/injecting them (`Events.released` / `Events.mapped`).

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch
from resin import EngineMetrics
from torch import Tensor

from kvrelay.cluster.messages import Generate, Prefill, Tokens, TokenScore
from kvrelay.cluster.pool import dense_export_bytes
from kvrelay.cluster.server import Events, SingleRankBackend, serve_worker
from kvrelay.cluster.settings import IDENTITY_MAPPER, DenseSettings
from kvrelay.engine.dense.memory import RunnerPlan, shared_runners
from kvrelay.engine.relay import Relay, Ticket
from kvrelay.kvcache import CarriedKV, SequenceKV
from kvrelay.mappers import IdentityMapper, KVMapper
from kvrelay.mappers.ridge import RidgeMapper
from kvrelay.models import ModelShape
from kvrelay.routes import Route


def received_kv(tensors: dict[str, Tensor]) -> SequenceKV:
    if "keys" not in tensors or "values" not in tensors:
        raise ValueError(f"expected keys and values in a received cache, got {sorted(tensors)}")
    return SequenceKV(tensors["keys"], tensors["values"])


@runtime_checkable
class RelaySteps(Protocol):
    @property
    def busy(self) -> bool: ...

    def submit(self, ticket: Ticket) -> Ticket: ...

    def export(self, prompt: list[int], length: int, cache_salt: str | None = None) -> Ticket: ...

    def cancel(self, ticket: Ticket) -> bool: ...

    def step(self) -> list[Ticket]: ...

    def metrics(self) -> dict[Route, EngineMetrics | None]: ...

    def runtime_stats(self) -> dict[Route, dict[str, Any]]: ...


@dataclass(slots=True)
class ActiveRequest:
    id: int
    ticket: Ticket
    sent: int = 0
    score_from: int | None = None
    carrying: bool = False
    pinned: bool = False
    cancelled: bool = False


@dataclass
class DenseBackend(SingleRankBackend):
    relay: RelaySteps
    export_kv_bytes_per_token: int = 0
    receive: Callable[[dict[str, Tensor]], CarriedKV] = received_kv
    _requests: dict[int, ActiveRequest] = field(default_factory=dict[int, ActiveRequest])
    _exports: dict[int, tuple[Ticket, bool]] = field(default_factory=dict[int, tuple[Ticket, bool]])

    @property
    def busy(self) -> bool:
        return (
            self.relay.busy
            or any(req.pinned for req in self._requests.values())
            or any(cancelled for _, cancelled in self._exports.values())
        )

    def generate(self, request: Generate, cache: dict[str, Tensor] | None) -> None:
        aligned = request.aligned
        score_from = request.score_from
        # Position 0 has no logprob. The relay refuses a request that neither scores nor generates.
        if score_from is not None and not 0 < score_from < len(request.prompt):
            raise ValueError(
                f"score_from must be in [1, {len(request.prompt) - 1}], got {score_from}"
            )
        ticket = Ticket(
            request.prompt,
            request.route,
            request.sampling.params(scores=score_from is not None),
            mapper=request.mapper,
            transfer_length=None if aligned is None else aligned.length,
            aligned=aligned,
            cache_salt=request.cache_salt,
            prompt_logprobs_start=score_from or 0,
        )
        if cache is not None:
            ticket.carried = self.receive(cache)
        self.relay.submit(ticket)
        carried = cache is not None
        self._requests[id(ticket)] = ActiveRequest(
            request.id, ticket, score_from=score_from, carrying=carried, pinned=carried
        )

    def export_bytes(self, length: int) -> int:
        return dense_export_bytes(self.export_kv_bytes_per_token, length)

    def prefill(self, request: Prefill) -> None:
        export = self.relay.export(request.prompt, request.length, cache_salt=request.cache_salt)
        self._exports[request.id] = (export, False)

    def cancel(self, id: int) -> bool:
        for key, active in list(self._requests.items()):
            if active.id == id:
                if not active.cancelled:
                    active.cancelled = True
                    active.carrying = False
                    self.relay.cancel(active.ticket)
                    if not active.pinned:
                        del self._requests[key]
                return True
        entry = self._exports.get(id)
        if entry is not None:
            if not entry[1]:
                self.relay.cancel(entry[0])
                self._exports[id] = (entry[0], True)
            return True
        return False

    def step(self) -> Events:
        events = Events()
        stepped = self.relay.step() if self.relay.busy else []
        # Release fetched pool ranges and emit `mapped` before finishing requests.
        for key, active in list(self._requests.items()):
            if active.pinned and (
                active.ticket.carried is None or active.ticket.mapped or active.ticket.done
            ):
                active.pinned = False
                events.released.append(active.id)
                if active.cancelled:
                    del self._requests[key]
                    continue
            if active.carrying and active.ticket.mapped:
                active.carrying = False
                events.mapped.append(active.id)
        for ticket in stepped:
            key = id(ticket)
            active = self._requests.get(key)
            if active is None or active.cancelled:
                continue
            done = ticket.done
            new = ticket.tokens[active.sent :]
            if new or done:
                scores = _prompt_scores(active) if done and active.score_from is not None else None
                events.tokens.append(Tokens(active.id, new, done, scores))
                active.sent += len(new)
            if done:
                del self._requests[key]
        for request_id, (export, cancelled) in list(self._exports.items()):
            if cancelled:
                if export.done:
                    del self._exports[request_id]
                    events.released_exports.append(request_id)
            elif (kv := export.exported) is not None:
                del self._exports[request_id]
                events.exports.append((request_id, {"keys": kv.keys, "values": kv.values}))
        return events

    def metrics(self) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        runtime_stats = self.relay.runtime_stats()
        for role, snapshot in self.relay.metrics().items():
            if snapshot is None:
                continue
            runner = snapshot.runner
            gpu = {} if runner is None else runner.forward_execution_seconds
            entry: dict[str, Any] = {"requests": dict(snapshot.requests), "gpu_seconds": dict(gpu)}
            if runner is not None:
                entry["cuda_graph_passes"] = dict(runner.cuda_graph_passes)
            if role in runtime_stats:
                entry.update(runtime_stats[role])
            metrics[str(role)] = entry
        return metrics


# Resin indexes prompt logprobs by position, and position i scores prompt[i] given prompt[:i].
def _prompt_scores(active: ActiveRequest) -> list[TokenScore]:
    assert active.score_from is not None
    prompt = active.ticket.prompt
    lease = active.ticket.lease
    raw = None if lease is None else lease.prompt_logprobs
    if raw is None or len(raw) < len(prompt):
        raise RuntimeError(f"request {active.id} finished without prompt logprobs")
    scores: list[TokenScore] = []
    for item in raw[active.score_from : len(prompt)]:
        if item is None:
            raise RuntimeError(f"request {active.id} is missing a prompt logprob")
        scores.append(TokenScore(item.logprob, list(item.top_logprobs)))
    return scores


type MapperLoader = Callable[[Path, ModelShape, torch.device], KVMapper]


def _load_ridge(path: Path, target: ModelShape, device: torch.device) -> KVMapper:
    del target
    return RidgeMapper.load(path).to(device, torch.bfloat16)


def build_dense_backend(
    settings: DenseSettings,
    device: torch.device,
    stack: ExitStack,
    *,
    receive: Callable[[dict[str, Tensor]], CarriedKV] = received_kv,
    load_mapper: MapperLoader = _load_ridge,
) -> DenseBackend:
    mapper_bytes = sum(
        Path(path).stat().st_size
        for path in set(settings.mappers.values())
        if path != IDENTITY_MAPPER and Path(path).exists()
    )
    plans = {
        role: RunnerPlan(
            Path(checkpoint),
            settings.shares[role],
            captures=role == Route.SOURCE,
            reserve_bytes=settings.reserves.get(role, 0)
            + (mapper_bytes if role == Route.TARGET else 0),
            tokens=settings.tokens.get(role, 0),
        )
        for role, checkpoint in settings.checkpoints.items()
    }
    runners = shared_runners(
        plans,
        device,
        memory=settings.memory,
        max_batch_size=settings.max_batch,
        context_length=settings.context_length,
        cuda_graphs=settings.cuda_graphs,
        max_pages=settings.max_pages,
    )
    target = runners.get(Route.TARGET)
    mappers: dict[str, KVMapper] = {}
    for name, path in settings.mappers.items():
        if path == IDENTITY_MAPPER:
            mappers[name] = IdentityMapper()
        else:
            if target is None:
                raise ValueError(f"mapper {name!r} requires a target runner")
            mappers[name] = load_mapper(Path(path), target.model.shape, device)
    relay = stack.enter_context(Relay(runners.get(Route.SOURCE), target, mappers))
    source = runners.get(Route.SOURCE)
    kv_bytes = 0 if source is None else source.model.shape.kv_bytes_per_token
    return DenseBackend(relay, kv_bytes, receive=receive)


if __name__ == "__main__":
    serve_worker(DenseSettings, build_dense_backend)
