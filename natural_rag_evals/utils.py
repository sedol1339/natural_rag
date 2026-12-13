"""Endpoint URL validation and atomic text writes."""
from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlparse

_ALLOWED_SCHEMES = ("http", "https")


def assert_http_url(url: str, *, what: str = "endpoint URL") -> str:
    """Return *url* unchanged if its scheme is http/https, else raise."""
    scheme = urlparse(url).scheme
    if scheme not in _ALLOWED_SCHEMES:
        raise ValueError(
            f"Refusing {what} {url!r}: only {'/'.join(_ALLOWED_SCHEMES)} is allowed"
        )
    return url


def atomic_write(path: Path, text: str) -> None:
    with NamedTemporaryFile(dir=path.parent, encoding="utf-8", mode="w", delete=False) as file:
        staging = Path(file.name)
        try:
            file.write(text)
            file.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
