"""Cabeceras de seguridad de todas las respuestas (docs/SEGURIDAD.md).

La interfaz de administración no debe poder mostrarse dentro de otra página (clickjacking). El
chat embebido no se ve afectado: es un componente web que carga la app anfitriona, no un iframe.
HSTS no va aquí: la app no termina TLS y le corresponde al proxy (docs/DESPLIEGUE.md).
"""

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

SECURITY_HEADERS = {
    "Content-Security-Policy": "frame-ancestors 'none'",
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
}


class SecurityHeadersMiddleware:
    """Middleware ASGI puro (sin buffer: no rompe el SSE)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS.items():
                    headers.setdefault(name, value)
            await send(message)

        await self.app(scope, receive, send_with_headers)
