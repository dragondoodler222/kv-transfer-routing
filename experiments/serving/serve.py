# Serves a cluster over HTTP until failure or signal (query_cli.py client).
# Teardown closes frontend (joining its router/ZMQ thread) before RunningCluster closes the router.

import sys
import threading
from argparse import Namespace

from experiments.context import Context
from experiments.serving.cluster import RunningCluster, Terminated, signals_ignored
from kvrelay.cluster.frontend import Frontend, UnavailableError
from kvrelay.routes import Route

# Cap how long HTTP threads get to flush 503 replies after cluster failure.
REPLIES_SECONDS = 2.0


def run(context: Context, args: Namespace) -> None:
    with RunningCluster(context, args.cluster, args.routes) as served:
        source, target = (context.text(model) for model in context.models)
        info = {
            "pair": context.pair.name,
            "source": context.pair.source.name,
            "target": context.pair.target.name,
            "cluster": served.cluster.name,
            "mappers": sorted({p.mapper for p in served.router.plans.values() if p.mapper}),
        }
        routes = {route: Route(served.cluster.answering(route)) for route in served.routes}
        texts = {Route.SOURCE: source, Route.TARGET: target}
        frontend = Frontend(served.router, texts, routes, info, args.token)
        serve(frontend, args.host, args.port, args.drain, f"serving {info}")


def serve(frontend: Frontend, host: str, port: int, drain: bool, banner: str) -> None:
    server = None
    started = False
    try:
        server = frontend.http_server(host, port)
        # Run serve_forever on a daemon thread so main can call shutdown() without deadlocking.
        http = threading.Thread(target=server.serve_forever, name="http", daemon=True)
        http.start()
        started = True
        print(f"{banner} on http://{host}:{port}", flush=True)
        serve_until_stopped(frontend, drain)
    finally:
        with signals_ignored():
            if server is not None:
                if started:
                    server.shutdown()
                server.server_close()
            frontend.close()
            frontend.drain(REPLIES_SECONDS)


def serve_until_stopped(frontend: Frontend, drain: bool) -> None:
    try:
        frontend.wait()
    except UnavailableError:
        print("the cluster failed. Stopping the server and killing the workers.", file=sys.stderr)
        raise
    except (KeyboardInterrupt, Terminated) as signal:
        if not drain:
            raise SystemExit(f"stopping at once on {describe(signal)}") from None
        print(f"draining on {describe(signal)}. A second signal stops at once.", flush=True)
        frontend.drain()
        # Re-raise if the cluster failed while draining.
        frontend.check()
        print("drained", flush=True)


def describe(signal: BaseException) -> str:
    return "SIGINT" if isinstance(signal, KeyboardInterrupt) else str(signal)
