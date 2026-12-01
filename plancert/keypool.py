"""Rotate across several Anthropic API keys (one per account).

Keys live in ``api_keys.txt`` at the repository root (git-ignored; see
``api_keys.example.txt``). Keys are used in file order. When the current key's
account runs out of credit, hits its spend limit, or the key is rejected, the
pool retires it and moves to the next one. Keys are never printed: logs show
only the label.

Usage::

    from plancert.keypool import KeyPool
    pool = KeyPool()
    msg = pool.call(lambda c: c.messages.create(model=..., max_tokens=..., messages=...))

For the Message Batches API, a batch belongs to the account that created it, so
record ``pool.label`` when you create a batch and fetch its results with
``pool.client_for(label)``.

The ``anthropic`` package is imported lazily, so the rest of ``plancert`` does
not depend on it.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Callable, Optional

DEFAULT_KEY_FILE = Path(__file__).resolve().parent.parent / "api_keys.txt"


class NoKeysLeft(RuntimeError):
    """Every key in the file is exhausted or invalid."""


OPENAI_PREFIX = "OPENAI"   # lines whose label starts with this hold OpenAI keys, never sent to Anthropic


def _key_lines(p: Path) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            label, key = (s.strip() for s in line.split("=", 1))
        else:
            label, key = "", line
        if not key or key.upper().startswith("PASTE"):
            continue
        out.append((label, key))
    return out


def _key_file(path: Optional[os.PathLike]) -> Path:
    p = Path(path or os.environ.get("PLANCERT_KEY_FILE") or DEFAULT_KEY_FILE)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. Copy api_keys.example.txt to api_keys.txt and paste your keys.")
    return p


def load_keys(path: Optional[os.PathLike] = None) -> list[tuple[str, str]]:
    """Read the Anthropic ``label = key`` lines (or bare keys). Skips comments, blanks, placeholders and
    OpenAI lines (label starting with ``OPENAI``)."""
    p = _key_file(path)
    keys: list[tuple[str, str]] = []
    for label, key in _key_lines(p):
        if label.upper().startswith(OPENAI_PREFIX):
            continue
        keys.append((label or f"key{len(keys) + 1}", key))
    if not keys:
        raise NoKeysLeft(f"No usable keys in {p} (only placeholders or comments).")
    return keys


def openai_key(path: Optional[os.PathLike] = None) -> str:
    """The OpenAI key from the ``OPENAI_API_KEY = ...`` line of api_keys.txt. Never printed."""
    p = _key_file(path)
    for label, key in _key_lines(p):
        if label.upper().startswith(OPENAI_PREFIX):
            return key
    raise NoKeysLeft(f"No OpenAI key in {p}: put it on the line 'OPENAI_API_KEY = ...'.")


def _error_code(err) -> str:
    body = getattr(err, "body", None)
    if isinstance(body, dict):
        e = body.get("error", body)
        if isinstance(e, dict):
            details = e.get("details") or {}
            if isinstance(details, dict) and details.get("error_code"):
                return str(details["error_code"])
    return ""


def retire_reason(err) -> Optional[str]:
    """Why ``err`` means this key cannot be used again, or None if it is an ordinary error.

    Covers: no credit left (400 "credit balance is too low", or 402 billing_error),
    a monthly spend cap (429 enforced_spend_limit_reached), and a revoked or invalid
    key (401). Ordinary rate limits (429 with retry-after) are left to the SDK's retries.
    """
    status = getattr(err, "status_code", None)
    if status is None:
        return None
    msg = str(getattr(err, "message", "") or err).lower()
    if status == 402:
        return "billing error (out of credit)"
    if status == 400 and "credit balance" in msg:
        return "out of credit"
    if status == 429 and (_error_code(err) == "enforced_spend_limit_reached"
                          or "spend limit" in msg):
        return "spend limit reached"
    if status == 401:
        return "key rejected (invalid or revoked)"
    return None


class KeyPool:
    def __init__(self, path: Optional[os.PathLike] = None,
                 log: Callable[[str], None] = print,
                 client_factory: Optional[Callable[[str], object]] = None,
                 max_retries: int = 4,
                 only: Optional[list[str]] = None):
        self._keys = load_keys(path)
        # Restrict the pool to some labels (argument, or PLANCERT_KEY_ONLY="account1,account2").
        only = only or [s.strip() for s in os.environ.get("PLANCERT_KEY_ONLY", "").split(",") if s.strip()]
        if only:
            unknown = set(only) - {lab for lab, _ in self._keys}
            if unknown:
                raise NoKeysLeft(f"labels not in the key file: {sorted(unknown)}")
            self._keys = [(lab, k) for lab, k in self._keys if lab in only]
        self._i = 0
        self._lock = threading.Lock()
        self._clients: dict[str, object] = {}
        self._factory = client_factory
        self._max_retries = max_retries
        self.retired: dict[str, str] = {}
        self.log = log

    def __repr__(self) -> str:  # never show keys
        return f"KeyPool(labels={self.labels}, current={self.label!r})"

    @property
    def labels(self) -> list[str]:
        return [lab for lab, _ in self._keys]

    @property
    def label(self) -> str:
        if self._i >= len(self._keys):
            raise NoKeysLeft(self._summary())
        return self._keys[self._i][0]

    def _make(self, key: str):
        if self._factory is not None:
            return self._factory(key)
        import anthropic
        # 2-minute timeout per HTTP call (the SDK default is 10 minutes), so a stalled connection is retried
        # instead of freezing a long batch run.
        return anthropic.Anthropic(api_key=key, max_retries=self._max_retries, timeout=120.0)

    def client_for(self, label: str):
        if label not in self._clients:
            key = dict(self._keys)[label]
            self._clients[label] = self._make(key)
        return self._clients[label]

    def client(self):
        return self.client_for(self.label)

    def _retire(self, idx: int, reason: str) -> None:
        with self._lock:
            if self._i != idx:  # another thread already moved on
                return
            lab = self._keys[idx][0]
            self.retired[lab] = reason
            self._i += 1
            nxt = self._keys[self._i][0] if self._i < len(self._keys) else None
            self.log(f"[keys] {lab}: {reason}; "
                     + (f"switching to {nxt}" if nxt else "no keys left"))

    def call(self, fn: Callable[[object], object]):
        """Run ``fn(client)``; on a credit/spend/auth failure, retire the key and retry on the next."""
        while True:
            idx = self._i
            if idx >= len(self._keys):
                raise NoKeysLeft(self._summary())
            try:
                return fn(self.client_for(self._keys[idx][0]))
            except Exception as err:  # classified below; anything else re-raised
                reason = retire_reason(err)
                if reason is None:
                    raise
                self._retire(idx, reason)

    def _summary(self) -> str:
        done = ", ".join(f"{k}: {v}" for k, v in self.retired.items()) or "none"
        return f"All {len(self._keys)} API keys are used up ({done}). Add a key to api_keys.txt."
