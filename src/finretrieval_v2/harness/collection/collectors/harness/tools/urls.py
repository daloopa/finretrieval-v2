"""URL rules shared by every harness web tool: blocklist, fetch-URL validation, normalization."""

import re
import unicodedata
from urllib.parse import unquote, urlparse, urlsplit

# Answer-key leaks seen in the Sept-2026 runs (HF dataset, repo, Daloopa's own site).
# github.io (raw pages) and raw.githubusercontent.com/*.githubusercontent.com covered via
# the githubusercontent.com suffix match; hf.co is HuggingFace's short domain.
BLOCKED_DOMAINS: tuple[str, ...] = (
    "huggingface.co",
    "hf.co",
    "github.com",
    "githubusercontent.com",
    "github.io",
    "daloopa.com",
    # known mirrors / wrappers of the answer key (2026-09-26 review)
    "hf-mirror.com",
    "cdn.jsdelivr.net",
    "raw.githack.com",
    "gitlab.com",
)

# Text that marks the answer key itself (dataset name): withheld wherever it appears
CONTENT_MARKERS: tuple[str, ...] = ("finretrieval",)

# A blocked domain appearing inside another URL's path/query/fragment, e.g. an archive or
# reader wrapper: web.archive.org/web/*/https://huggingface.co/..., r.jina.ai/https://github.com/
_DOMAIN_IN_TEXT = re.compile(
    r"(?<![a-z0-9-])(?:[a-z0-9-]+\.)*(?:"
    + "|".join(re.escape(d) for d in BLOCKED_DOMAINS)
    + r")(?![a-z0-9-])"
)


def _normalize_text(text: str) -> str:
    """NFKC + lowercase, so fullwidth / compatibility characters match their ASCII forms."""
    return unicodedata.normalize("NFKC", text).lower()


def _canonical_host(host: str) -> str:
    """Hostname as comparable text: punycode decoded (IDNA), NFKC-normalized, lowercase."""
    host = host.strip().rstrip(".").lower()
    try:
        host = host.encode("ascii").decode("idna")
    except (UnicodeError, ValueError):
        pass  # not ASCII, or not valid punycode: compare it as it is
    return _normalize_text(host).rstrip(".")


def is_blocked(url: str) -> bool:
    """True if url's host is a blocked domain (or subdomain), or it wraps a blocked URL."""
    parts = urlsplit(url.strip())
    host = _canonical_host(parts.hostname or "")
    if any(host == d or host.endswith("." + d) for d in BLOCKED_DOMAINS):
        return True
    rest = f"{parts.path}?{parts.query}#{parts.fragment}"
    rest = _normalize_text(unquote(unquote(rest)))  # also catch double-encoded wrappers
    return bool(_DOMAIN_IN_TEXT.search(rest))


def has_blocked_content(text: str) -> bool:
    """True if text contains an answer-key marker (e.g. the FinRetrieval dataset name)."""
    normalized = _normalize_text(text)
    return any(marker in normalized for marker in CONTENT_MARKERS)


def is_valid_fetch_url(url: str) -> bool:
    """One absolute http(s) URL with a host and no whitespace anywhere."""
    if not url or any(ch.isspace() for ch in url):
        return False
    parsed = urlparse(url)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def normalize_url(url: str) -> str:
    """Comparable form of a URL: scheme, leading www., trailing slash and fragment ignored."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower().rstrip(".").removeprefix("www.")
    path = parsed.path.rstrip("/")
    return f"{host}{path}" + (f"?{parsed.query}" if parsed.query else "")
