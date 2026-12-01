import gzip
import zlib
from typing import Callable, List, Set

from fastapi import HTTPException, Request, Response
from fastapi.routing import APIRoute

try:
    import brotli
except ImportError:
    brotli = None

try:
    import grpc
except ImportError:
    grpc = None


class GzipRequest(Request):
    """Request that transparently decodes a compressed body.

    Content-Encoding tokens are case-insensitive (RFC 9110) and a request may carry
    multiple codings (e.g. "gzip, br"), decoded here in reverse order of application.
    Supported codings: gzip, deflate (zlib-wrapped or raw), br (only when the optional
    ``brotli`` package is installed) and identity. Any other coding fails with
    HTTP 415 instead of surfacing as an opaque JSON parse error downstream.
    """

    async def body(self) -> bytes:
        if not hasattr(self, "_body"):
            body = await super().body()
            encodings = [
                token.strip().lower()
                for header in self.headers.getlist("Content-Encoding")
                for token in header.split(",")
                if token.strip()
            ]
            for encoding in reversed(encodings):
                if encoding == "identity":
                    continue
                if encoding == "gzip":
                    body = gzip.decompress(body)
                elif encoding == "deflate":
                    try:
                        body = zlib.decompress(body)
                    except zlib.error:
                        # some clients send raw (RFC 1951) deflate without the zlib wrapper
                        body = zlib.decompress(body, -zlib.MAX_WBITS)
                elif encoding == "br" and brotli is not None:
                    body = brotli.decompress(body)
                else:
                    raise HTTPException(
                        status_code=415,
                        detail="Unsupported Content-Encoding: '{}' (supported: gzip, deflate{})".format(
                            encoding, ", br" if brotli is not None else ""),
                    )
            self._body = body  # noqa
        return self._body


class GzipRoute(APIRoute):
    def get_route_handler(self) -> Callable:
        original_route_handler = super().get_route_handler()

        async def custom_route_handler(request: Request) -> Response:
            request = GzipRequest(request.scope, request.receive)
            return await original_route_handler(request)

        return custom_route_handler


def parse_grpc_errors(errors: List[str]) -> Set:
    if grpc is None:
        return set()
    try:
        typed_errors = {
            int(e) if e.isdigit() else e.lower().replace("-", " ").replace("_", " ")
            for e in errors
        }
        if len(typed_errors) == 1 and next(iter(typed_errors)) in ("true", "false"):
            return set(grpc.StatusCode if next(iter(typed_errors)) == "true" else [])
        return {e for e in grpc.StatusCode if typed_errors.intersection(e.value)}
    except (ValueError, TypeError):
        pass
    return set()
