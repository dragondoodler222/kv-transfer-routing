# HTTP frontend for a serving cluster. Only `_loop`'s thread touches the Router, while HTTP threads
# tokenize, enqueue `(RouterRequest, Future)` pairs, and block until all routes answer or time out.

import hmac
import queue
import threading
import time
from collections.abc import Mapping
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Annotated, Any

import msgspec

from kvrelay.alignment import TokenAlignment
from kvrelay.cluster.messages import MAX_U32, Sampling
from kvrelay.cluster.router import Router, RouterRequest, Timeline
from kvrelay.routes import Route
from kvrelay.text import CHAT, ModelText, chat_text, is_chat, native_tokens, transfer_alignment

REPLY_SECONDS = 120.0
# Bounds both drain wait time and per-client thread hold time.
MAX_REPLY_SECONDS = 3600.0
MAX_BODY_BYTES = 16 * 1024**2
IDLE_SECONDS = 0.05
ACTIVE_POLL_SECONDS = 0.002
SOCKET_SECONDS = 60.0


class GenerateBody(msgspec.Struct, forbid_unknown_fields=True):
    prompt: str | None = None
    messages: list[dict[str, Any]] | None = None
    tokens: list[Annotated[int, msgspec.Meta(ge=0, le=MAX_U32)]] | None = None
    routes: list[str] | None = None
    max_tokens: Annotated[int, msgspec.Meta(ge=1, le=MAX_U32)] = 256
    temperature: Annotated[float, msgspec.Meta(ge=0)] = 0.0
    thinking: bool = False
    timeout: Annotated[float, msgspec.Meta(gt=0, le=MAX_REPLY_SECONDS)] | None = None


class UnavailableError(RuntimeError):
    pass


class ReplyTimeoutError(TimeoutError):
    pass


def transfer_request(
    route: str, source: ModelText, target: ModelText, text: str, sampling: Sampling
) -> RouterRequest:
    ids = target.prompt(text)
    transferred = len(ids) - native_tokens(target, text, ids, is_chat(text), None)
    if transferred < 1:
        raise ValueError("the prompt is no longer than what the target computes itself")
    if source.tokens_match(target):
        aligned = TokenAlignment.identity(ids, transferred)
    else:
        aligned = transfer_alignment(source, target, text, None, transferred)
        if aligned is None:
            raise ValueError("no source token ends within the part of the prompt to transfer")
    return RouterRequest(route, ids, sampling, aligned)


class Frontend:
    def __init__(
        self,
        router: Router,
        texts: Mapping[Route, ModelText],
        answering: Mapping[str, Route],
        info: Mapping[str, Any],
        token: str | None = None,
    ) -> None:
        self.router = router
        self.texts = dict(texts)
        self.answering = dict(answering)
        self.info = dict(info)
        self.token = token
        self.shared_tokens = texts[Route.SOURCE].tokens_match(texts[Route.TARGET])
        self._requests: queue.Queue[tuple[RouterRequest, Future[Timeline], bool]] = queue.Queue()
        self._waiting: dict[int, Future[Timeline]] = {}
        self._failure: BaseException | None = None
        self._refusal: str | None = None
        self._active = 0
        self._pending_submit = 0
        self._stopping = False
        # Guards `_failure`, `_refusal`, `_active`, `_pending_submit`, `_stopping`, and `_waiting`.
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._closed = threading.Event()
        self._ended = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # Timed-out requests keep running on workers (no cancel message) with ignored Futures.
    def generate(self, body: GenerateBody) -> dict[str, Any]:
        routes = list(self.answering) if body.routes is None else body.routes
        if not routes or any(route not in self.answering for route in routes):
            raise ValueError(f"routes must be some of {list(self.answering)}")
        timeout = REPLY_SECONDS if body.timeout is None else body.timeout
        # Validate every route before submitting so one bad route leaves none running.
        requests: dict[str, RouterRequest] = {}
        for route in routes:
            requests[route] = self.request(route, body)
            self.router.check(requests[route])
        futures = {route: self.submit(request, checked=True) for route, request in requests.items()}
        deadline = time.monotonic() + timeout
        answers: dict[str, Any] = {}
        for route, future in futures.items():
            try:
                timeline = future.result(max(0.0, deadline - time.monotonic()))
            except TimeoutError:
                message = f"{route} didn't answer within {timeout:g} s"
                raise ReplyTimeoutError(f"{message}. It still runs on the workers.") from None
            answers[route] = self._answer(route, timeline)
        return {"routes": answers}

    def request(self, route: str, body: GenerateBody) -> RouterRequest:
        text = self.texts[self.answering[route]]
        sampling = Sampling(body.max_tokens, body.temperature, text.eos_ids)
        prompt = self._prompt(body)
        plan = self.router.plans[route]
        if isinstance(prompt, str) and plan.maps:
            return transfer_request(route, self.texts[Route.SOURCE], text, prompt, sampling)
        if isinstance(prompt, str):
            return RouterRequest(route, text.prompt(prompt), sampling)
        return RouterRequest(route, prompt, sampling)

    def submit(self, request: RouterRequest, *, checked: bool = False) -> Future[Timeline]:
        future: Future[Timeline] = Future()
        with self._lock:
            if self._refusal is not None:
                raise UnavailableError(self._refusal)
            self._pending_submit += 1
            self._requests.put((request, future, checked))
        self.router.wake()
        return future

    # Wake periodically so Python signal handlers run promptly on the main thread.
    def wait(self) -> None:
        while not self._ended.wait(0.5):
            pass
        self.check()

    def check(self) -> None:
        with self._lock:
            failure = self._failure
        if failure is not None:
            raise UnavailableError("the cluster failed") from failure

    def _is_idle(self) -> bool:
        return not (self._active or self._waiting or self._pending_submit)

    def _notify_if_idle(self) -> None:
        if self._is_idle():
            self._idle.notify_all()

    def drain(self, timeout: float | None = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._lock:
            self._stopping = True
            while not self._is_idle():
                left = 0.5 if deadline is None else min(0.5, deadline - time.monotonic())
                if left <= 0:
                    return False
                self._idle.wait(left)
        return True

    def _admit(self) -> bool:
        with self._lock:
            if self._stopping:
                return False
            self._active += 1
            return True

    def _release(self) -> None:
        with self._lock:
            self._active -= 1
            self._notify_if_idle()

    def http_server(self, host: str, port: int) -> ThreadingHTTPServer:
        frontend = self

        class Handler(BaseHTTPRequestHandler):
            timeout = SOCKET_SECONDS

            def do_GET(self) -> None:
                if self.path == "/health":
                    with frontend._lock:
                        ok = frontend._refusal is None and not frontend._stopping
                    self._reply(200 if ok else 503, {"ok": ok})
                elif self.path == "/":
                    self._reply(200, frontend.info | {"routes": list(frontend.answering)})
                else:
                    self._reply(404, {"error": f"no {self.path}"})

            def _read_body(self) -> bytes | None:
                given_length = self.headers.get("Content-Length")
                if given_length is None:
                    self._reply(411, {"error": "send a Content-Length"})
                    return None
                try:
                    length = int(given_length)
                except ValueError:
                    length = -1
                if length < 0:
                    self._reply(400, {"error": "Content-Length must be a byte count"})
                    return None
                if length > MAX_BODY_BYTES:
                    self._reply(413, {"error": f"bodies are at most {MAX_BODY_BYTES} bytes"})
                    return None
                try:
                    raw = self.rfile.read(length)
                except OSError:
                    self.close_connection = True
                    return None
                if len(raw) < length:
                    self.close_connection = True
                    return None
                return raw

            def do_POST(self) -> None:
                # Read the whole body before replying so unread data never resets the socket.
                raw = self._read_body()
                if raw is None:
                    return
                given = self.headers.get("Authorization", "")
                if frontend.token is not None and not hmac.compare_digest(
                    given, f"Bearer {frontend.token}"
                ):
                    self._reply(401, {"error": "send Authorization: Bearer <token>"})
                    return
                if self.path != "/generate":
                    self._reply(404, {"error": f"no {self.path}"})
                    return
                if not frontend._admit():
                    self._reply(503, {"error": "the server is stopping"})
                    return
                try:
                    self._reply(*self._outcome(raw))
                finally:
                    frontend._release()

            def _outcome(self, raw: bytes) -> tuple[int, dict[str, Any]]:
                try:
                    body = msgspec.json.decode(raw, type=GenerateBody)
                    return 200, frontend.generate(body)
                except (ValueError, KeyError, TypeError) as error:
                    return 400, {"error": str(error)}
                except UnavailableError as error:
                    return 503, {"error": str(error)}
                except ReplyTimeoutError as error:
                    return 504, {"error": str(error)}
                except Exception as error:
                    return 500, {"error": f"{type(error).__name__}: {error}"}

            def _reply(self, status: int, body: dict[str, Any]) -> None:
                data = msgspec.json.encode(body)
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    self.wfile.flush()
                except OSError:
                    self.close_connection = True

            def log_message(self, format: str, *args: Any) -> None:
                pass

        return ThreadingHTTPServer((host, port), Handler)

    def close(self) -> None:
        self._closed.set()
        self.router.wake()
        self._thread.join()

    def _loop(self) -> None:
        failure: BaseException | None = None
        try:
            while not self._closed.is_set():
                block = not self._waiting
                while True:
                    try:
                        request, future, checked = self._requests.get(block, IDLE_SECONDS)
                    except queue.Empty:
                        break
                    block = False
                    try:
                        id = self.router.generate(request, checked=checked)
                    except ValueError as error:
                        with self._lock:
                            self._pending_submit -= 1
                            self._notify_if_idle()
                        future.set_exception(error)
                        continue
                    with self._lock:
                        self._pending_submit -= 1
                        self._waiting[id] = future
                timeout = ACTIVE_POLL_SECONDS if self._waiting else 0.0
                for id in self.router.poll(timeout):
                    with self._lock:
                        future = self._waiting.pop(id)
                        self._notify_if_idle()
                    future.set_result(self.router.timelines.pop(id))
        except BaseException as error:
            failure = error
        finally:
            self._end(failure)

    # Give each Future its own exception so concurrent HTTP threads don't share mutable tracebacks.
    def _end(self, failure: BaseException | None) -> None:
        refusal = "the server stopped" if failure is None else f"the cluster failed: {failure}"
        with self._lock:
            self._failure = failure
            self._refusal = refusal
            self._pending_submit = 0
            for future in self._waiting.values():
                future.set_exception(UnavailableError(refusal))
            self._waiting.clear()
            while not self._requests.empty():
                self._requests.get_nowait()[1].set_exception(UnavailableError(refusal))
            self._idle.notify_all()
        self._ended.set()

    def _prompt(self, body: GenerateBody) -> list[int] | str:
        given = [body.prompt, body.messages, body.tokens]
        if sum(part is not None for part in given) != 1:
            raise ValueError("send exactly one of prompt, messages or tokens")
        if body.tokens is not None:
            if not self.shared_tokens:
                raise ValueError("the source and target tokenize differently. Send text")
            if not body.tokens:
                raise ValueError("tokens must be a list of token ids")
            return body.tokens
        if body.prompt is not None:
            if CHAT in body.prompt:
                raise ValueError("a prompt can't hold NUL characters")
            return body.prompt
        assert body.messages is not None
        if not body.messages:
            raise ValueError("messages must hold at least one turn")
        for turn in body.messages:
            role, content = turn.get("role"), turn.get("content")
            if not (isinstance(role, str) and isinstance(content, str)):
                raise ValueError("messages must be a list of {role, content} turns of strings")
            if CHAT in role or CHAT in content:
                raise ValueError("a message can't hold NUL characters")
        return chat_text(body.messages, thinking=body.thinking)

    def _answer(self, route: str, timeline: Timeline) -> dict[str, Any]:
        if timeline.error is not None:
            raise ValueError(f"{route}: {timeline.error}")
        text = self.texts[self.answering[route]]
        tokens = timeline.tokens
        finish = "stop" if tokens and tokens[-1] in text.eos_ids else "length"
        first = timeline.token_times[0] - timeline.sent if timeline.token_times else None
        done = timeline.done - timeline.sent if timeline.done is not None else None
        answer: dict[str, Any] = {
            "prompt_tokens": timeline.prompt_tokens,
            "text": text.decode(tokens),
            "tokens": tokens,
            "finish": finish,
            "first_token_seconds": first,
            "seconds": done,
        }
        if timeline.extra:
            answer["extra"] = dict(timeline.extra)
        return answer
