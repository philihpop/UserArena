#!/usr/bin/env python3
"""Download every UserArena image into a local cache that `--image-cache` can use.

The cache layout is the one simulator/images.py:ImageStore expects:
    <cache_dir>/<sha256(url)>.image      (raw bytes, as served by the CDN)
so after this script finishes, `python -m evaluation run --image-cache <cache_dir>`
never touches the network.

Usage (run where there is internet, e.g. a Snellius login node):
    python prefetch_images.py --repo ~/UserArena \
        --data ~/UserArena/data/sessions.jsonl \
        --cache /scratch-shared/$USER/userarena_image_cache --workers 16

    # check only, no downloads (e.g. inside the GPU job):
    python prefetch_images.py --repo ... --data ... --cache ... --verify-only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from io import BytesIO
from pathlib import Path


def collect_urls(data_path: Path) -> list[str]:
    """Every remote image reference in the dataset (feed, per-step GUI, product pages)."""
    urls: set[str] = set()

    def walk(obj):
        if isinstance(obj, dict):
            for value in obj.values():
                walk(value)
        elif isinstance(obj, list):
            for value in obj:
                walk(value)
        elif isinstance(obj, str) and obj.startswith("https://"):
            urls.add(obj)

    with data_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                walk(json.loads(line))
    return sorted(urls)


def cache_file(cache_dir: Path, url: str) -> Path:
    # Must match ImageStore.load: sha256(source.encode()).hexdigest() + ".image"
    return cache_dir / (sha256(url.encode()).hexdigest() + ".image")


def is_valid_image(path: Path) -> bool:
    """Header + structure check only (Image.verify); never decodes pixels, so memory stays flat."""
    from PIL import Image

    try:
        with Image.open(BytesIO(path.read_bytes())) as img:
            img.verify()
        return True
    except Exception:
        return False


def fetch_one(url: str, cache_dir: Path, retries: int, timeout: int,
              check_existing: bool = True) -> tuple[str, str]:
    from PIL import Image
    from simulator.images import DEFAULT_IMAGE_HOSTS, _image_url, _read_remote_image

    target = cache_file(cache_dir, url)
    if target.is_file() and target.stat().st_size > 0:
        # A previous run killed mid-write (ImageStore writes non-atomically) can leave
        # a truncated file; re-download those instead of trusting them.
        if not check_existing or is_valid_image(target):
            return url, "cached"
        target.unlink()
    parsed = _image_url(url, DEFAULT_IMAGE_HOSTS)  # same allowlist check as the simulator
    last_error = "unknown"
    for attempt in range(retries):
        try:
            payload = _read_remote_image(parsed, timeout)
            with Image.open(BytesIO(payload)) as img:
                img.verify()  # reject truncated/HTML responses
            tmp = target.with_suffix(f".tmp{os.getpid()}_{attempt}")
            tmp.write_bytes(payload)
            tmp.replace(target)  # atomic: a crash never leaves a half-written cache file
            return url, "downloaded"
        except Exception as exc:  # network errors, HTTP errors, bad image bytes
            last_error = type(exc).__name__ + ": " + str(exc)[:120]
            time.sleep(min(2 ** attempt, 30))
    return url, "failed " + last_error


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, type=Path, help="UserArena repo root")
    parser.add_argument("--data", required=True, type=Path, help="sessions.jsonl")
    parser.add_argument("--cache", required=True, type=Path, help="cache directory")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--verify-only", action="store_true",
                        help="Do not download; exit 1 if any image is missing")
    parser.add_argument("--deep-verify", action="store_true",
                        help="With --verify-only, also structure-check every cached file")
    parser.add_argument("--no-check-existing", action="store_true",
                        help="Trust existing cache files without checking them (faster resume)")
    args = parser.parse_args()

    sys.path.insert(0, str(args.repo.resolve()))
    args.cache.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None  # long product pages are tall; we only verify, never decode
    for stale in args.cache.glob("*.tmp*"):  # leftovers from a killed run of this script
        stale.unlink(missing_ok=True)

    urls = collect_urls(args.data)
    print(f"{len(urls)} unique image URLs in {args.data}", flush=True)

    if args.verify_only:
        missing = [u for u in urls if not cache_file(args.cache, u).is_file()]
        corrupt = []
        if args.deep_verify:
            corrupt = [u for u in urls if u not in set(missing)
                       and not is_valid_image(cache_file(args.cache, u))]
        print(f"missing: {len(missing)}  corrupt: {len(corrupt)}")
        for url in (missing + corrupt)[:20]:
            print("  ", url)
        return 1 if (missing or corrupt) else 0

    counts = {"cached": 0, "downloaded": 0, "failed": 0}
    failures = []
    start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch_one, u, args.cache, args.retries, args.timeout,
                               not args.no_check_existing)
                   for u in urls]
        for done, future in enumerate(as_completed(futures), 1):
            url, status = future.result()
            key = status.split()[0]
            counts[key] += 1
            if key == "failed":
                failures.append(f"{url}\t{status}")
            if done % 1000 == 0 or done == len(urls):
                import resource
                rate = done / max(time.time() - start, 1e-6)
                peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
                print(f"[{done}/{len(urls)}] {counts}  {rate:.1f} img/s  "
                      f"peak RSS {peak_mb:.0f} MB", flush=True)

    if failures:
        log = args.cache / "failed_urls.tsv"
        log.write_text("\n".join(failures) + "\n", encoding="utf-8")
        print(f"{len(failures)} failures written to {log}; rerun the script to retry them")
        return 1
    print("All images cached.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())