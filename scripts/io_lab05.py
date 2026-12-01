"""Lab 5 counter-benchmark: an I/O-bound job, where threads DO scale under the GIL.

    uv run python scripts/io_lab05.py [--urls 100] [--latency 0.05]

Starts a local HTTP server whose every response takes ``--latency`` seconds
(simulating a remote site), then fetches ``--urls`` pages with 1..50 threads.
While a thread waits in ``socket.recv`` it has released the GIL.
"""

from __future__ import annotations

import argparse
import multiprocessing
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def serve(latency: float, port_queue: multiprocessing.Queue[int]) -> None:
    """Runs in its own process, so the server does not compete for our GIL."""

    class Slow(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def do_GET(self) -> None:
            time.sleep(latency)  # the "network"
            body = b"x" * 2048
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *a: object) -> None:  # silence
            pass

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 128  # listen() backlog; the default 5 would serialize 20+ clients

    server = Server(("127.0.0.1", 0), Slow)
    port_queue.put(server.server_port)
    server.serve_forever()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--urls", type=int, default=100)
    p.add_argument("--latency", type=float, default=0.05)
    p.add_argument("--runs", type=int, default=3)
    args = p.parse_args()

    ctx = multiprocessing.get_context("spawn")
    port_queue: multiprocessing.Queue[int] = ctx.Queue()
    server = ctx.Process(target=serve, args=(args.latency, port_queue), daemon=True)
    server.start()
    base = f"http://127.0.0.1:{port_queue.get(timeout=30)}"
    urls = [f"{base}/page/{i}" for i in range(args.urls)]

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # local server: never via a proxy

    def fetch(url: str) -> int:
        with opener.open(url) as r:
            return len(r.read())

    print(f"{args.urls} URLs, {args.latency * 1000:.0f} ms latency each\n")
    print("| Threads | Wall (s, median) | Speedup |")
    print("|---|---|---|")
    base_wall = None
    for n in (1, 5, 20, 50):
        walls = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            with ThreadPoolExecutor(n) as pool:
                assert sum(pool.map(fetch, urls)) == 2048 * args.urls
            walls.append(time.perf_counter() - t0)
        wall = statistics.median(walls)
        base_wall = base_wall or wall
        print(f"| {n} | {wall:.2f} | {base_wall / wall:.1f}× |", flush=True)
    server.terminate()


if __name__ == "__main__":
    main()
