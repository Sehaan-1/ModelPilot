"""Tests for compressed request body handling (GzipRequest in serving/utils.py).

The Content-Encoding check used to be a case-sensitive substring test for
'gzip' only; codings are now normalized (case-insensitive tokens, possibly
multiple per RFC 9110), deflate is supported via stdlib zlib, brotli via the
optional 'brotli' package, and unsupported codings fail with HTTP 415.
"""
import asyncio
import gzip
import zlib

import pytest
from fastapi import HTTPException

import modelpilot.serving.utils as serving_utils
from modelpilot.serving.utils import GzipRequest

PAYLOAD = b'{"x0": 4.5, "x1": 4.5}'


def _make_request(body: bytes, *encoding_headers: str) -> GzipRequest:
    headers = [(b"content-encoding", e.encode()) for e in encoding_headers]
    scope = {"type": "http", "method": "POST", "headers": headers}
    state = {"sent": False}

    async def receive():
        if not state["sent"]:
            state["sent"] = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.request", "body": b"", "more_body": False}

    return GzipRequest(scope, receive)


def _body(req: GzipRequest) -> bytes:
    return asyncio.run(req.body())


def test_gzip_lowercase_decodes():
    req = _make_request(gzip.compress(PAYLOAD), "gzip")
    assert _body(req) == PAYLOAD


@pytest.mark.parametrize("encoding", ["GZip", "GZIP", "gZip", " gzip "])
def test_gzip_coding_token_is_case_insensitive(encoding):
    # content-coding tokens are case-insensitive (RFC 9110) - these used to pass
    # through undecompressed and fail downstream with a JSON parse error
    req = _make_request(gzip.compress(PAYLOAD), encoding)
    assert _body(req) == PAYLOAD


def test_no_encoding_passes_through():
    assert _body(_make_request(PAYLOAD)) == PAYLOAD
    assert _body(_make_request(PAYLOAD, "identity")) == PAYLOAD


def test_deflate_zlib_wrapped_decodes():
    req = _make_request(zlib.compress(PAYLOAD), "deflate")
    assert _body(req) == PAYLOAD


def test_deflate_raw_stream_decodes():
    compressor = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    raw = compressor.compress(PAYLOAD) + compressor.flush()
    req = _make_request(raw, "deflate")
    assert _body(req) == PAYLOAD


def test_multiple_codings_decode_in_reverse_application_order():
    # "deflate, gzip" means: deflate applied first, gzip applied last -> decode gzip first
    body = gzip.compress(zlib.compress(PAYLOAD))
    req = _make_request(body, "deflate, gzip")
    assert _body(req) == PAYLOAD


def test_multiple_content_encoding_headers():
    body = gzip.compress(zlib.compress(PAYLOAD))
    req = _make_request(body, "deflate", "gzip")
    assert _body(req) == PAYLOAD


def test_unsupported_encoding_raises_415():
    req = _make_request(b"whatever", "compress")
    with pytest.raises(HTTPException) as exc:
        _body(req)
    assert exc.value.status_code == 415
    assert "compress" in exc.value.detail


def test_brotli_without_package_raises_415(monkeypatch):
    monkeypatch.setattr(serving_utils, "brotli", None)
    req = _make_request(b"whatever", "br")
    with pytest.raises(HTTPException) as exc:
        _body(req)
    assert exc.value.status_code == 415
    assert "br" in exc.value.detail


def test_brotli_decodes_when_package_installed():
    brotli = pytest.importorskip("brotli")
    req = _make_request(brotli.compress(PAYLOAD), "br")
    assert _body(req) == PAYLOAD


def test_body_is_cached():
    req = _make_request(gzip.compress(PAYLOAD), "gzip")
    first = _body(req)
    # second call must return the cached decoded body, not re-decompress
    assert asyncio.run(req.body()) == first
