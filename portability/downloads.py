"""Resumable, atomic HTTPS downloads with mandatory published integrity metadata."""
import hashlib
import json
import time
import urllib.request
from pathlib import Path

from .network import urlopen, network_error


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fetch_json(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'portable-yolo-training/1'})
    with urlopen(req, timeout=45) as response:
        return json.load(response)


def download(url, target, sha256, size=None, retries=3):
    if not url.startswith('https://') or len(sha256) != 64:
        raise ValueError('HTTPS and a SHA256 checksum are required for resource downloads')
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and digest(target) == sha256:
        return target
    part = target.with_suffix(target.suffix + '.part')
    if part.is_file() and (size is None or part.stat().st_size == size) and digest(part) == sha256:
        part.replace(target)
        return target
    error = None
    for attempt in range(1, retries + 1):
        try:
            offset = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(url, headers={'User-Agent': 'portable-yolo-training/1',
                                                       'Range': f'bytes={offset}-'})
            print(f'Downloading {target.name}, attempt {attempt}/{retries}, resuming at {offset:,} bytes', flush=True)
            with urlopen(req, timeout=90) as response:
                resumed = response.status == 206 and response.headers.get('Content-Range', '').startswith(f'bytes {offset}-')
                with part.open('ab' if resumed else 'wb') as out:
                    last = time.monotonic()
                    while block := response.read(1024 * 1024):
                        out.write(block)
                        if time.monotonic() - last > 5:
                            print(f'  {out.tell():,}' + (f' / {size:,} bytes' if size else ' bytes'), flush=True)
                            last = time.monotonic()
            if (size is not None and part.stat().st_size != size) or digest(part) != sha256:
                part.unlink(missing_ok=True)
                raise ValueError(f'Integrity verification failed for {target.name}')
            part.replace(target)
            return target
        except Exception as exc:
            error = exc
            # A complete but corrupt partial must not be resumed indefinitely.
            if size and part.exists() and part.stat().st_size >= size:
                part.unlink()
            if attempt < retries:
                time.sleep(attempt)
    raise RuntimeError(f'Cannot download {target.name}: {network_error(error)}. Retry startup; partial downloads are retained.')
