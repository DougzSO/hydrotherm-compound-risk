"""Remote download with fallback URLs, SHA-256 manifest and access date.

Writes only under `review_dir` (guarded by `craei.storage.assert_heavy_path`). A download that
announces more than `max_bytes` (default 20 GB, D221) is refused before any byte is written.
"""

import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from craei.manifest import Manifest
from craei.storage import assert_heavy_path

MAX_BYTES_DEFAULT = 20 * 10**9
_CHUNK = 1 << 20


class SizeLimitError(RuntimeError):
    """The announced or received size exceeds the limit; the author decides (D221)."""


def fetch(key: str, urls: list[str], dest: Path, manifest: Manifest, max_bytes: int = MAX_BYTES_DEFAULT, opener=None) -> dict:
    """Download the first working URL of `urls` to `dest` and register it in `manifest`.

    Returns the manifest entry, extended with `url`, `accessed_at` and `tried` (URLs that failed).
    A file already registered and intact is not downloaded again.
    """
    dest = assert_heavy_path(Path(dest))
    if manifest.is_intact(key):
        return manifest.entries[key]
    opener = opener or urllib.request.urlopen
    tried: list[str] = []
    for url in urls:
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with opener(url, timeout=60) as resp, open(tmp, "wb") as out:
                length = resp.headers.get("Content-Length")
                if length is not None and int(length) > max_bytes:
                    raise SizeLimitError(f"{url} announces {int(length)} bytes > {max_bytes}")
                total = 0
                for chunk in iter(lambda: resp.read(_CHUNK), b""):
                    total += len(chunk)
                    if total > max_bytes:
                        raise SizeLimitError(f"{url} exceeded {max_bytes} bytes")
                    out.write(chunk)
        except SizeLimitError:
            tmp.unlink(missing_ok=True)
            raise
        except OSError as exc:  # URLError and HTTPError are OSError subclasses
            tmp.unlink(missing_ok=True)
            tried.append(f"{url} ({exc})")
            continue
        tmp.replace(dest)
        entry = manifest.register(key, dest, origin=url, route="review_download")
        entry["url"] = url
        entry["accessed_at"] = datetime.now(UTC).isoformat()
        entry["tried"] = tried
        manifest.save()
        return entry
    raise OSError(f"all URLs failed for {key}: {tried}")
