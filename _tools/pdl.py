"""多连接并行下载器（应对单连接被限速的海外源）。

用法:
    python pdl.py <url> -o <output> [-c 16]
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CHUNK = 4 * 1024 * 1024
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"


def head_info(url: str) -> tuple[int, bool]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        length = int(r.headers.get("Content-Length") or 0)
        ranges = r.headers.get("Accept-Ranges", "").lower() == "bytes"
    if length == 0:
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            cr = r.headers.get("Content-Range")
            if cr and "/" in cr:
                length = int(cr.split("/")[-1])
            ranges = r.status == 206
    return length, ranges


def fetch_range(url: str, start: int, end: int, path: str, retries: int = 8) -> int:
    want = end - start + 1
    for attempt in range(retries):
        try:
            done = os.path.getsize(path) if os.path.exists(path) else 0
            if done >= want:
                return done
            req = urllib.request.Request(
                url, headers={"User-Agent": UA, "Range": f"bytes={start + done}-{end}"}
            )
            with urllib.request.urlopen(req, timeout=60) as r, open(path, "ab") as f:
                while True:
                    chunk = r.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            if os.path.getsize(path) >= want:
                return want
        except Exception as e:  # noqa: BLE001
            print(f"  [retry {attempt+1}] {start}-{end}: {e}", file=sys.stderr)
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"分块下载失败 {start}-{end}")


def download(url: str, out: Path, connections: int = 16) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    length, supports = head_info(url)
    print(f"[pdl] {url}\n      size={length/1e6:.1f} MB ranges={supports} conns={connections}")
    if length and out.exists() and out.stat().st_size == length:
        print("[pdl] 已存在且大小一致，跳过")
        return out

    if not supports or length == 0:
        print("[pdl] 服务器不支持分块，退化为单连接")
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as r, open(out, "wb") as f:
            shutil_len = 0
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                shutil_len += len(chunk)
        return out

    n = max(1, min(connections, (length + CHUNK - 1) // CHUNK))
    part_size = (length + n - 1) // n
    parts = []
    for i in range(n):
        s = i * part_size
        e = min(length - 1, s + part_size - 1)
        parts.append((s, e, out.with_suffix(out.suffix + f".part{i:02d}")))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(fetch_range, url, s, e, str(p)) for s, e, p in parts]
        for fut in as_completed(futs):
            fut.result()
    dt = time.time() - t0
    print(f"[pdl] 分块完成 {length/1e6:.1f} MB / {dt:.1f}s = {length/1e6/dt:.2f} MB/s")

    with open(out, "wb") as fo:
        for _, _, p in parts:
            with open(p, "rb") as fi:
                while True:
                    chunk = fi.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    fo.write(chunk)
            p.unlink()
    got = out.stat().st_size
    print(f"[pdl] 合并完成 {out} {got/1e6:.1f} MB", "OK" if got == length else "大小不一致!")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("-c", "--connections", type=int, default=16)
    a = ap.parse_args()
    download(a.url, Path(a.out), a.connections)
