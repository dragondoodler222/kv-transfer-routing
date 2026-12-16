# Interactive/piped CLI client for a running cluster HTTP frontend (`make serve`).

import argparse
import http.client
import json
import math
import os
import shutil
import sys
import textwrap
import time
from collections.abc import Iterator
from importlib import import_module
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

SERVER_FILE = Path.home() / ".cache" / "kvrelay" / "server.json"
COLORS = {"source": "36", "target": "32", "transfer": "35"}
# Use gray instead of dim because some terminals can't combine dim with bold.
GRAY, BOLD = "90", "1"
# Client timeout exceeds server reply timeout by MARGIN_SECONDS so server timeouts surface first.
SERVER_REPLY_SECONDS = 120
MARGIN_SECONDS = 60


def style(text: str, *codes: str, readline: bool = False) -> str:
    if not sys.stdout.isatty():
        return text
    start, end = ("\001", "\002") if readline else ("", "")
    return f"{start}\033[{';'.join(codes)}m{end}{text}{start}\033[0m{end}"


def positive_seconds(text: str) -> float:
    value = float(text)
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError("must be a positive finite number of seconds")
    return value


def questions() -> Iterator[str]:
    if not sys.stdin.isatty():
        for line in sys.stdin:
            if line.strip():
                yield line.strip()
        return
    # Side-effect import enables line editing and history in input().
    import_module("readline")

    while True:
        try:
            # Wrap ANSI codes in \001/\002 so readline computes prompt width correctly.
            line = input(style("> ", BOLD, GRAY, readline=True)).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if line:
            yield line


def block(route: str, answer: dict[str, object], width: int) -> str:
    tokens = answer["tokens"]
    assert isinstance(tokens, list)
    header = style(route, BOLD, COLORS.get(route, "0"))
    header += style(f"  {len(tokens)} tokens, {answer['finish']}", GRAY)
    text = str(answer["text"]).strip() or "(empty)"
    lines = [
        textwrap.fill(line, width, initial_indent="  ", subsequent_indent="  ") if line else ""
        for line in text.splitlines()
    ]
    return header + "\n" + "\n".join(lines) + "\n"


def http_error(error: HTTPError) -> str:
    try:
        return str(json.loads(error.read())["error"])
    except (ValueError, KeyError, TypeError):
        return error.reason


def reachable(url: str) -> None:
    try:
        with urlopen(f"{url.rstrip('/')}/health", timeout=10):
            return
    except HTTPError as error:
        if error.code == 503:
            raise SystemExit(
                f"the server at {url} is stopping or its cluster failed. Its log says which."
            ) from None
        raise SystemExit(f"the server at {url} failed its health check ({error.code})") from None
    except OSError as error:
        reason = getattr(error, "reason", error)
        raise SystemExit(
            f"can't reach the server at {url} ({reason}). It may have stopped: start one with "
            "`make serve PAIR=... MAPPER=... CLUSTER=...`."
        ) from None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=os.environ.get("KVRELAY_URL"))
    parser.add_argument("--token", default=os.environ.get("KVRELAY_TOKEN"))
    parser.add_argument("--routes")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument(
        "--timeout", type=positive_seconds, help="seconds the server waits for answers"
    )
    args = parser.parse_args()
    if not args.url and SERVER_FILE.exists():
        server = json.loads(SERVER_FILE.read_text())
        args.url = server["url"]
        if not args.token:
            args.token = server["token"]
        if sys.stdin.isatty():
            print(style(f"{server['name']} at {args.url}", GRAY))
    if not args.url:
        raise SystemExit(
            "no server: start one with `make serve PAIR=... MAPPER=... CLUSTER=...`, or pass --url"
        )
    reachable(args.url)
    headers = {"Content-Type": "application/json"}
    if args.token:
        headers["Authorization"] = f"Bearer {args.token}"
    width = min(shutil.get_terminal_size().columns, 100)
    waited = (SERVER_REPLY_SECONDS if args.timeout is None else args.timeout) + MARGIN_SECONDS
    routes = None
    if args.routes is not None:
        routes = [route.strip() for route in args.routes.split(",") if route.strip()]
        if not routes:
            raise SystemExit("--routes must name at least one route")
    for prompt in questions():
        body: dict[str, object] = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens,
        }
        if routes:
            body["routes"] = routes
        if args.timeout is not None:
            body["timeout"] = args.timeout
        request = Request(f"{args.url.rstrip('/')}/generate", json.dumps(body).encode(), headers)
        start = time.perf_counter()
        try:
            with urlopen(request, timeout=waited) as response:
                reply = json.load(response)
        except HTTPError as error:
            print(style(f"error {error.code}: {http_error(error)}", BOLD, "31"))
            continue
        # urllib wraps connect/send timeouts in URLError(reason=TimeoutError).
        except (OSError, http.client.HTTPException) as error:
            reason = getattr(error, "reason", error)
            if isinstance(reason, TimeoutError):
                raise SystemExit(
                    f"no reply from {args.url} in {waited:g} s. The server may still be working."
                ) from None
            reachable(args.url)
            raise SystemExit(f"no reply from {args.url}: {reason}") from None
        except json.JSONDecodeError as error:
            raise SystemExit(f"invalid JSON reply from {args.url}: {error}") from None
        if not sys.stdin.isatty():
            print(style(f"> {prompt}", BOLD, GRAY))
        print()
        for route, answer in reply["routes"].items():
            print(block(route, answer, width))
        seconds = time.perf_counter() - start
        counts = "/".join(map(str, sorted({a["prompt_tokens"] for a in reply["routes"].values()})))
        print(style(f"{counts} prompt tokens, {seconds:.1f} s", GRAY))
        print(style("-" * width, GRAY), flush=True)


if __name__ == "__main__":
    main()
