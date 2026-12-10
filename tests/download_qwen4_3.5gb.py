#!/usr/bin/env python3
"""Fast 8-thread resumable HuggingFace repo downloader with mirror fallback."""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

REPO = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB"
DEST = Path(r"D:\lamq-models\Qwen4-35B-A3B-3.5GB-split")
HOSTS = ["https://huggingface.co", "https://hf-mirror.com"]
WORKERS = 8

print_lock = Lock()
done_bytes = 0
total_bytes = 0
start_ts = time.time()


def fetch_tree() -> tuple[str, list[dict]]:
    for host in HOSTS:
        try:
            url = f"{host}/api/models/{REPO}/tree/main"
            req = urllib.request.Request(url, headers={"User-Agent": "lamq-dl/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                items = json.loads(resp.read().decode("utf-8"))
            files = [
                {"path": it["path"], "size": int(it.get("size", 0))}
                for it in items
                if it.get("type") == "file" and not it["path"].startswith(".") and it["path"] != "README.md"
            ]
            print(f"[INFO] Using host {host}, {len(files)} files found.", flush=True)
            return host, files
        except Exception as e:
            print(f"[WARN] Host {host} failed: {e}", flush=True)
    raise RuntimeError("All HuggingFace hosts failed")


def download_one(primary_host: str, item: dict) -> str:
    global done_bytes
    rel = item["path"]
    size = item["size"]
    target = DEST / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == size:
        return f"SKIP {rel}"

    part = DEST / (rel + ".part")
    hosts_order = [primary_host] + [h for h in HOSTS if h != primary_host]

    for attempt in range(1, 6):
        host = hosts_order[0] if attempt <= 3 else hosts_order[-1]
        existing = part.stat().st_size if part.exists() else 0
        if existing > size:
            part.unlink()
            existing = 0
        url = f"{host}/{REPO}/resolve/main/{rel}?download=true"
        headers = {"User-Agent": "lamq-dl/1.0"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                mode = "ab" if (existing > 0 and resp.status == 206) else "wb"
                if mode == "wb" and existing > 0:
                    existing = 0
                with open(part, mode) as f:
                    while True:
                        chunk = resp.read(512 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        with print_lock:
                            done_bytes += len(chunk)
            if part.stat().st_size == size or size == 0:
                if target.exists():
                    target.unlink()
                part.rename(target)
                with print_lock:
                    gb_done = done_bytes / (1024**3)
                    gb_tot = total_bytes / (1024**3)
                    mbps = (done_bytes / (1024**2)) / max(time.time() - start_ts, 0.1)
                    print(f"[OK] {rel} ({size/(1024**2):.1f} MB) | Total {gb_done:.2f}/{gb_tot:.2f} GB ({mbps:.1f} MB/s)", flush=True)
                return f"OK {rel}"
        except Exception as e:
            with print_lock:
                print(f"[RETRY {attempt}/5] {rel} via {host}: {e}", flush=True)
            time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"Failed to download {rel}")


def main() -> None:
    global done_bytes, total_bytes
    DEST.mkdir(parents=True, exist_ok=True)
    host, files = fetch_tree()
    total_bytes = sum(f["size"] for f in files)
    for f in files:
        p = DEST / f["path"]
        if p.exists() and p.stat().st_size == f["size"]:
            done_bytes += f["size"]
    print(f"[INFO] Total size: {total_bytes/(1024**3):.2f} GB (already have {done_bytes/(1024**3):.2f} GB)", flush=True)

    # Sort largest first so big files overlap nicely across 8 workers
    files.sort(key=lambda x: -x["size"])
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(download_one, host, it) for it in files]
        for fut in as_completed(futs):
            fut.result()
    print(f"\n[DONE] All {len(files)} files downloaded to {DEST}!", flush=True)


if __name__ == "__main__":
    main()
