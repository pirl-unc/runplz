"""Compare streamed and ranged GCS downloads. Uses loopback unless --manifest is given."""

import argparse
import hashlib
import json
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from runplz import storage
from runplz.storage.object_store import GCSProvider, gcs_profile

MIB = 1024**2
BLOCK = bytes(range(256)) * 1024


@contextmanager
def fixture(mib):
    """A deterministic loopback source with a 2 ms delay per 256 KiB per stream."""
    size = mib * MIB
    sha = hashlib.sha256()
    for _ in range(size // len(BLOCK)):
        sha.update(BLOCK)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if "alt=media" not in self.path:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"generation": "1", "size": size}).encode())
                return
            byte_range = self.headers.get("Range")
            start, end = 0, size - 1
            if byte_range:
                start, end = map(int, byte_range.removeprefix("bytes=").split("-"))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("x-goog-generation", "1")
            self.end_headers()
            for _ in range(start, end + 1, len(BLOCK)):
                time.sleep(0.002)
                self.wfile.write(BLOCK)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield (
                [
                    storage.ref(f"gs://fake/{i}", version="1", digest="sha256:" + sha.hexdigest())
                    for i in range(2)
                ],
                f"http://127.0.0.1:{server.server_port}",
            )
        finally:
            server.shutdown()
            thread.join()


def compare(refs, endpoint, directory, repeats):
    provider = GCSProvider()
    for trial in range(repeats):
        for count in (1, 2):
            for concurrency in (1, 4) if trial % 2 == 0 else (4, 1):
                profile = gcs_profile(
                    "trial",
                    endpoint=endpoint,
                    anonymous=bool(endpoint),
                    max_concurrency=concurrency,
                )
                with tempfile.TemporaryDirectory(dir=directory) as dest:
                    with ThreadPoolExecutor(count) as pool:
                        started = time.perf_counter()
                        futures = [
                            pool.submit(
                                provider.materialize, ref, Path(dest) / str(i), profile=profile
                            )
                            for i, ref in enumerate(refs[:count])
                        ]
                        results = [f.result() for f in futures]
                        elapsed = time.perf_counter() - started
                    if any(r.verified_digest != r.ref.digest for r in results):
                        raise RuntimeError("Unverified download")
                    total = sum(r.bytes_written for r in results)
                    print(
                        json.dumps(
                            dict(
                                source="loopback" if endpoint else "gcs",
                                trial=trial + 1,
                                objects=count,
                                per_object_limit=concurrency,
                                bytes=total,
                                wall_seconds=round(elapsed, 4),
                                mib_s=round(total / elapsed / MIB, 2),
                                downloads=[
                                    dict(
                                        transfer_seconds=r.transfer_seconds,
                                        verification_seconds=r.verification_seconds,
                                        peak_concurrency=r.peak_concurrency,
                                        retries=r.retries,
                                    )
                                    for r in results
                                ],
                            )
                        ),
                        flush=True,
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, help="Private JSON file with two pinned GCS inputs"
    )
    parser.add_argument("--directory", type=Path, help="Directory for temporary downloads")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use at least one trial")
    if args.manifest is None:
        with fixture(96) as (refs, endpoint):
            compare(refs, endpoint, args.directory, args.repeats)
    else:
        try:
            rows = json.loads(args.manifest.read_text())
            if len(rows) != 2 or any(
                not r["uri"].startswith("gs://")
                or not re.fullmatch("[1-9][0-9]*", r["generation"])
                or not re.fullmatch("sha256:[0-9a-f]{64}", r["digest"])
                for r in rows
            ):
                parser.error("Expected two generation-pinned GCS inputs with SHA-256")
            refs = [
                storage.ref(r["uri"], version=r["generation"], digest=r["digest"]) for r in rows
            ]
            compare(refs, None, args.directory, args.repeats)
        except Exception as exc:
            parser.error(f"GCS benchmark failed ({type(exc).__name__})")


if __name__ == "__main__":
    main()
