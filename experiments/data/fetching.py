"""Shared parts of the download scripts in this package (standard library only; ``arrays_digest`` needs numpy).

The scripts in ``experiments/data`` download inputs that the dataset repository does not redistribute from their
original sources and check them against the files the study read.  This module holds what they share:

- ``Log``: time-stamped lines, printed and appended to ``<folder>/fetch.log``;
- ``download``: an HTTP GET into ``<file>.part`` that resumes after an interruption (Range requests; a server that
  ignores the range sends the whole file again); connection errors, timeouts and HTTP 408, 429 and 5xx are retried;
- ``fetch``: one file from a list of URLs, put in place only when its size, md5 (when the source publishes one) and
  SHA-256 equal the values recorded for the copy the study used; a file with other content stays in ``<file>.part`` and
  the script stops;
- ``write_sha256_list``: the ``sha256.txt`` of a folder (digest, name and size of every file a script placed there);
- ``arrays_digest``: the SHA-256 over named arrays (name, dtype, shape and data), which compares converted files whose
  bytes change between runs or library versions while their arrays do not (``torch.save``, ``np.savez_compressed``).
"""
from __future__ import annotations

import hashlib
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

RETRIES, RETRY_DELAY = 10, 30         # download attempts after the first, seconds between failed attempts
TIMEOUT = 300                         # seconds without data before an attempt fails
TRANSIENT_HTTP = {408, 429, 500, 502, 503, 504}
BLOCK = 1 << 22


class Log:
    """Time-stamped lines, printed and appended to ``<folder>/fetch.log``; ``stop`` logs a line and exits with
    status 1."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / 'fetch.log'

    def __call__(self, msg):
        line = f'[{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}] {msg}'
        print(line, flush=True)
        with open(self.path, 'a') as f:
            f.write(line + '\n')

    def stop(self, msg):
        self(msg)
        raise SystemExit(1)


def digest(path, algorithm='sha256'):
    """Hex digest of a file (read in 4 MiB blocks)."""
    h = hashlib.new(algorithm)
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(BLOCK), b''):
            h.update(block)
    return h.hexdigest()


def _total(response):
    """Size of the whole file from a response: the total of Content-Range for a 206, Content-Length for a 200."""
    if response.status == 206:
        tail = response.headers.get('Content-Range', '').rpartition('/')[2]
        return int(tail) if tail.isdigit() else None
    length = response.headers.get('Content-Length', '')
    return int(length) if length.isdigit() else None


def download(url, part, log, size=None, retries=RETRIES, delay=RETRY_DELAY, timeout=TIMEOUT):
    """Download ``url`` into the file ``part``, resuming from the bytes already in it.  The expected size is ``size``
    or, without it, the size the server reports; a read that ends short is resumed.  Stops (``log.stop``) when the
    server reports another size than ``size``, on an HTTP error that is not transient, and after ``retries`` failed
    attempts."""
    part = Path(part)
    total = size
    for attempt in range(retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if total is not None and have == total:
            return
        if total is not None and have > total:                 # longer than the file: start again
            part.unlink()
            have = 0
        request = urllib.request.Request(url, headers={'Range': f'bytes={have}-'} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                reported = _total(response)
                if size is not None and reported is not None and reported != size:
                    log.stop(f'{part.name}: {url} reports {reported} bytes, the copy the study used has {size}')
                total = total if total is not None else reported
                resumed = bool(have) and response.status == 206
                with open(part, 'ab' if resumed else 'wb') as f:
                    shutil.copyfileobj(response, f, BLOCK)
            if total is None or part.stat().st_size == total:
                return
            continue                                           # ended short: resume at once
        except urllib.error.HTTPError as e:
            if e.code == 416 and have and total is None:       # nothing left to send: the part file is complete
                return
            if e.code not in TRANSIENT_HTTP or attempt == retries:
                log.stop(f'{part.name}: HTTP {e.code} from {url}')
        except (urllib.error.URLError, OSError) as e:
            if attempt == retries:
                log.stop(f'{part.name}: download from {url} failed: {e}')
        time.sleep(delay)
    log.stop(f'{part.name}: incomplete after {retries + 1} attempts ({part.stat().st_size} bytes)')


def fetch(urls, target, sha256, log, size=None, md5=None, retries=RETRIES, delay=RETRY_DELAY, timeout=TIMEOUT,
          quiet=False):
    """Put the file into ``target``, checked against the copy the study used.

    A ``target`` that already holds a file with the expected SHA-256 is kept; one with other content is not
    overwritten (the script stops).  Otherwise the file is downloaded into ``<target>.part`` from the first URL of
    ``urls`` (a string or a list; a URL that fails is followed by the next), its size (``size``), md5 (``md5``, when the
    source publishes one) and SHA-256 are compared with the recorded values, and only a file that equals all of them is
    renamed to ``target``.  A file with another digest is left in ``<target>.part`` and the script stops.  ``quiet``
    logs only failures (for long lists of small files)."""
    target = Path(target)
    urls = [urls] if isinstance(urls, str) else list(urls)
    note = (lambda msg: None) if quiet else log
    if target.is_file():
        if (size is None or target.stat().st_size == size) and digest(target) == sha256:
            note(f'{target.name}: present, SHA-256 equal to the copy the study used')
            return target
        log.stop(f'{target} exists with other content; it is not overwritten (move it aside and run again)')
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + '.part')
    started = time.time()
    for i, url in enumerate(urls):
        note(f'{target.name}: downloading {url}')
        try:
            download(url, part, log, size=size, retries=retries, delay=delay, timeout=timeout)
            break
        except SystemExit:
            if i == len(urls) - 1:
                raise
            log(f'{target.name}: trying the next source')
    got = part.stat().st_size
    if size is not None and got != size:
        log.stop(f'{part}: {got} bytes, the copy the study used has {size}')
    if md5 is not None and digest(part, 'md5') != md5:
        log.stop(f'{part}: md5 differs from the md5 the source publishes ({md5}); delete the file and run again')
    found = digest(part)
    if found != sha256:
        log.stop(f'{part}: SHA-256 {found} differs from the copy the study used ({sha256}); the file is left there '
                 'and not used')
    part.replace(target)
    note(f'{target.name}: {got} bytes in {int(time.time() - started)} s, SHA-256 equal to the copy the study used')
    return target


def write_sha256_list(folder, files):
    """Write ``<folder>/sha256.txt``: one line per file (SHA-256, path relative to the folder or, for a file outside it,
    the absolute path, size in bytes)."""
    folder = Path(folder)
    lines = []
    for p in map(Path, files):
        name = p.relative_to(folder) if p.is_relative_to(folder) else p
        lines.append(f'{digest(p)}  {name}  {p.stat().st_size}\n')
    (folder / 'sha256.txt').write_text(''.join(lines))


def arrays_digest(items):
    """SHA-256 over the name, dtype, shape and bytes of named arrays, in the given order."""
    import numpy as np
    h = hashlib.sha256()
    for name, a in items:
        a = np.ascontiguousarray(a)
        h.update(f'{name}|{a.dtype.str}|{a.shape}\n'.encode())
        h.update(a.tobytes())
    return h.hexdigest()
