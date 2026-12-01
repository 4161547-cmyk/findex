"""A local mirror of the corpus as a website, with realistic latency and failures.

    uv run python scripts/mirror_site.py data/ --port 8765 --latency 0.05

* ``/`` links to the first pages; ``/doc/<id>`` renders document <id> as HTML
  and links to 8 other documents (a fixed pseudo-random graph);
* every response is delayed by ``--latency`` seconds (simulated network);
* ``--fail-rate`` of page requests answer ``503`` (transient: the crawler retries);
* ``/doc/13`` answers ``429 Retry-After: 1`` the first time it is requested;
* ``/loop/a`` <-> ``/loop/b`` is an endless redirect loop;
* ``/robots.txt`` disallows ``/private/`` (linked from every page, never fetched).

This is the site used for the Lab 6 benchmark: a site I own, so I may hit it
with 20 concurrent requests. Real sites get ``--per-host 2 --delay 0.5``.
"""

from __future__ import annotations

import argparse
import html
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from findex.corpus import iter_paths, read_text
from findex.index import title_of


def make_server(root: Path, port: int, latency: float, fail_rate: float, seed: int = 0) -> ThreadingHTTPServer:
    paths = list(iter_paths(root))
    n = len(paths)
    rng = random.Random(seed)
    graph = {i: [rng.randrange(n) for _ in range(8)] for i in range(n)}
    served_429: set[int] = set()
    lock = threading.Lock()
    fail_rng = random.Random(seed + 1)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def send(self, status: int, body: str = "", headers: dict[str, str] | None = None) -> None:
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            time.sleep(latency)
            path = self.path.split("?")[0]
            if path == "/robots.txt":
                self.send(200, "User-agent: *\nDisallow: /private/\n", {"Content-Type": "text/plain"})
            elif path == "/":
                links = "".join(f'<li><a href="/doc/{i}">document {i}</a></li>' for i in range(min(n, 20)))
                self.send(
                    200,
                    f"<title>findex mirror</title><main><h1>Mirror</h1><ul>{links}</ul>"
                    '<a href="/loop/a">loop</a></main>',
                )
            elif path in ("/loop/a", "/loop/b"):
                self.send(302, "", {"Location": "/loop/b" if path == "/loop/a" else "/loop/a"})
            elif path.startswith("/doc/") and path[5:].isdigit() and int(path[5:]) < n:
                i = int(path[5:])
                with lock:
                    first_13 = i == 13 and i not in served_429
                    served_429.add(i)
                    fail = fail_rng.random() < fail_rate
                if first_13:
                    self.send(429, "slow down", {"Retry-After": "1"})
                    return
                if fail:
                    self.send(503, "try again")
                    return
                text = read_text(paths[i])
                rel = paths[i].relative_to(root).as_posix()
                title = html.escape(title_of(text, rel))
                links = "".join(f'<a href="/doc/{j}">doc {j}</a> ' for j in graph[i])
                body = "".join(f"<p>{html.escape(par)}</p>" for par in text.split("\n\n"))
                self.send(
                    200,
                    f"<html><head><title>{title}</title></head><body><nav>{links}"
                    f'<a href="/private/admin">admin</a></nav><main>{body}</main></body></html>',
                )
            else:
                self.send(404, "not found")

        def log_message(self, format: str, *args: object) -> None:
            pass

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 256

        def handle_error(self, request: object, client_address: object) -> None:
            pass  # a crawler that stops at max_pages hangs up mid-response: that is expected

    return Server(("127.0.0.1", port), Handler)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--latency", type=float, default=0.05)
    p.add_argument("--fail-rate", type=float, default=0.02)
    args = p.parse_args()
    server = make_server(args.root, args.port, args.latency, args.fail_rate)
    print(f"serving {args.root} on http://127.0.0.1:{args.port}/ (latency {args.latency * 1000:.0f} ms)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
