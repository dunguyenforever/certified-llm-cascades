"""Offline checks of API-key rotation (no network, no real keys)."""
import contextlib
import tempfile
from pathlib import Path

from plancert.keypool import KeyPool, NoKeysLeft, load_keys, openai_key, retire_reason


class FakeErr(Exception):
    def __init__(self, status, message="", body=None):
        super().__init__(message)
        self.status_code, self.message, self.body = status, message, body


@contextlib.contextmanager
def raises(exc):
    try:
        yield
    except exc:
        return
    raise AssertionError(f"{exc.__name__} not raised")


def _write(text):
    p = Path(tempfile.mkdtemp()) / "api_keys.txt"
    p.write_text(text, encoding="utf-8")
    return p


def test_load_skips_comments_and_placeholders():
    p = _write("# c\n\na = k1\nb = PASTE-KEY-HERE\nk3\n")
    assert load_keys(p) == [("a", "k1"), ("key2", "k3")]


def test_openai_line_is_kept_apart():
    p = _write("a = k1\nOPENAI_API_KEY = sk-test\n")
    assert load_keys(p) == [("a", "k1")]           # never offered to Anthropic
    assert openai_key(p) == "sk-test"
    with raises(NoKeysLeft):
        openai_key(_write("a = k1\nOPENAI_API_KEY = PASTE-KEY-HERE\n"))


def test_only_placeholders_raises():
    with raises(NoKeysLeft):
        load_keys(_write("a = PASTE-KEY-HERE\n"))


def test_retire_reason_classes():
    assert retire_reason(FakeErr(400, "Your credit balance is too low to access the Anthropic API"))
    assert retire_reason(FakeErr(402, "billing"))
    assert retire_reason(FakeErr(401, "invalid x-api-key"))
    body = {"type": "error", "error": {"type": "rate_limit_error",
                                       "details": {"error_code": "enforced_spend_limit_reached"}}}
    assert retire_reason(FakeErr(429, "limit", body))
    assert retire_reason(FakeErr(429, "rate limited")) is None
    assert retire_reason(FakeErr(400, "max_tokens: bad")) is None
    assert retire_reason(ValueError("x")) is None


def test_rotation_and_exhaustion():
    p = _write("a = k1\nb = k2\n")
    logs = []
    pool = KeyPool(p, log=logs.append, client_factory=lambda key: key)
    used = []

    def fn(client):
        used.append(client)
        if client == "k1":
            raise FakeErr(400, "Your credit balance is too low")
        return "ok"

    assert pool.call(fn) == "ok" and used == ["k1", "k2"] and pool.label == "b"
    assert "k1" not in " ".join(logs) and "a: out of credit" in logs[0]
    assert "k1" not in repr(pool) and "k2" not in repr(pool)

    with raises(NoKeysLeft):
        pool.call(lambda c: (_ for _ in ()).throw(FakeErr(402, "billing")))


def test_ordinary_error_is_not_swallowed():
    pool = KeyPool(_write("a = k1\nb = k2\n"), log=lambda s: None,
                   client_factory=lambda key: key)
    with raises(FakeErr):
        pool.call(lambda c: (_ for _ in ()).throw(FakeErr(400, "bad request")))
    assert pool.label == "a"
