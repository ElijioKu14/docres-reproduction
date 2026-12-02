"""Read a remote ZIP over HTTP range requests, so we can list it and extract only some members
(e.g. the test split) without downloading the whole archive.

  list:    python tools/remote_zip.py list <url> [prefix]          -> member count + total size per top-level dir
  extract: python tools/remote_zip.py extract <url> <prefix> <outdir> -> extracts members starting with <prefix>
  option:  --prime <public share url>   open the share link first (anonymous OneDrive/SharePoint cookies)

The URL must support "Range: bytes=" requests (checked first). Bytes actually transferred are counted and printed.
"""
import io
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url, prime=None):
        self.s = requests.Session(); self.s.headers.update(UA)
        if prime:  # open a public share link first so the session holds its anonymous cookies (no login)
            self.s.get(prime, timeout=60)
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=60)
        if r.status_code != 206:
            raise RuntimeError(f"server does not honour Range (status {r.status_code})")
        self.url = r.url  # follow redirects once
        self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0
        self.transferred = 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        for attempt in range(5):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
                if r.status_code == 206:
                    break
            except requests.RequestException:
                pass
            time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"range read failed at {self.pos}")
        data = r.content
        self.pos += len(data); self.transferred += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


def main():
    prime = None
    if "--prime" in sys.argv:
        k = sys.argv.index("--prime"); prime = sys.argv[k + 1]; del sys.argv[k:k + 2]
    cmd, url = sys.argv[1], sys.argv[2]
    f = HttpRangeFile(url, prime)
    # 16 MB buffer: fewer HTTP range requests (1 MB gave only ~0.3 MB/s on OneDrive/SharePoint)
    z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=16 << 20))
    print(f"archive size {f.size/1e9:.2f} GB, {len(z.infolist())} members, index read: {f.transferred/1e6:.1f} MB")
    if cmd == "list":
        pre = sys.argv[3] if len(sys.argv) > 3 else ""
        agg = defaultdict(lambda: [0, 0, 0])
        for i in z.infolist():
            if not i.filename.startswith(pre) or i.is_dir():
                continue
            parts = i.filename.split("/")
            key = "/".join(parts[:3]) if len(parts) > 3 else "/".join(parts[:-1])
            agg[key][0] += 1; agg[key][1] += i.compress_size; agg[key][2] += i.file_size
        for k in sorted(agg):
            n, c, u = agg[k]
            print(f"{k:60s} {n:7d} files  {c/1e9:7.3f} GB compressed  {u/1e9:7.3f} GB")
        tot_c = sum(v[1] for v in agg.values())
        print(f"TOTAL with prefix '{pre}': {sum(v[0] for v in agg.values())} files, {tot_c/1e9:.3f} GB to transfer")
    elif cmd == "extract":
        pre, out = sys.argv[3], Path(sys.argv[4])
        mem = [i for i in z.infolist() if i.filename.startswith(pre) and not i.is_dir()]
        need = sum(i.compress_size for i in mem)
        print(f"extracting {len(mem)} members, {need/1e9:.3f} GB compressed -> {out}", flush=True)
        t0 = time.time()
        for k, i in enumerate(mem):
            dst = out / i.filename
            if dst.exists() and dst.stat().st_size == i.file_size:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            with z.open(i) as src, open(dst, "wb") as fo:
                fo.write(src.read())
            if (k + 1) % 500 == 0:
                print(f"  {k+1}/{len(mem)} files, {f.transferred/1e9:.2f} GB transferred, {time.time()-t0:.0f} s", flush=True)
        print(f"done: {len(mem)} files, {f.transferred/1e9:.2f} GB transferred in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
