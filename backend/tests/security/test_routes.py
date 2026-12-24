"""Ninguna ruta de la API queda pública, ni abierta a no administradores, por accidente."""

import uuid

from fastapi.testclient import TestClient

from app.db.models import User
from app.main import API_PREFIX, create_app
from app.security.auth import get_current_user

PUBLIC = {
    ("GET", f"{API_PREFIX}/health"),
    ("POST", f"{API_PREFIX}/auth/login"),
    ("POST", f"{API_PREFIX}/auth/refresh"),
    ("POST", f"{API_PREFIX}/auth/logout"),
    # Recuperar la contraseña: quien la perdió no puede tener sesión.
    ("GET", f"{API_PREFIX}/auth/password/forgot"),
    ("POST", f"{API_PREFIX}/auth/password/forgot"),
    ("POST", f"{API_PREFIX}/auth/password/reset"),
    # Entrar con Google o Microsoft: quien las llama aún no tiene sesión.
    ("GET", f"{API_PREFIX}/auth/oidc"),
    ("GET", f"{API_PREFIX}/auth/oidc/{{provider_id}}/start"),
    ("GET", f"{API_PREFIX}/auth/oidc/{{provider_id}}/callback"),
}


def test_toda_ruta_de_la_api_fuera_de_la_lista_exige_sesion() -> None:
    application = create_app()
    client = TestClient(application)
    # El esquema OpenAPI lista todas las rutas, también las de routers incluidos.
    paths = application.openapi()["paths"]
    checked = []
    for path, operations in paths.items():
        for method in operations:
            key = (method.upper(), path)
            if key in PUBLIC:
                continue
            url = path.replace("{", "").replace("}", "")
            response = client.request(method.upper(), url)
            assert response.status_code == 401, f"{key} → {response.status_code}"
            checked.append(key)
    assert ("GET", f"{API_PREFIX}/providers/catalog") in checked
    assert ("GET", f"{API_PREFIX}/auth/me") in checked


# Escrituras que puede hacer un usuario sin permisos de administrador. Una ruta nueva que
# modifica algo exige administrador o se agrega aquí a propósito.
USER_WRITES = {
    ("POST", f"{API_PREFIX}/auth/password"),  # la propia, y pide la actual
    # Los dos pasos propios: piden la contraseña o un código.
    ("POST", f"{API_PREFIX}/auth/two-factor/start"),
    ("POST", f"{API_PREFIX}/auth/two-factor/enable"),
    ("POST", f"{API_PREFIX}/auth/two-factor/disable"),
    ("POST", f"{API_PREFIX}/chat"),
    ("POST", f"{API_PREFIX}/chat/stream"),
    ("POST", f"{API_PREFIX}/chat/{{turn_id}}/cancel"),
    ("PATCH", f"{API_PREFIX}/conversations/{{conversation_id}}"),
    ("DELETE", f"{API_PREFIX}/conversations/{{conversation_id}}"),
    ("PUT", f"{API_PREFIX}/conversations/{{conversation_id}}/messages/{{message_id}}/rating"),
    ("POST", f"{API_PREFIX}/saved-questions"),
    ("DELETE", f"{API_PREFIX}/saved-questions/{{question_id}}"),
    ("POST", f"{API_PREFIX}/dashboards"),
    ("PATCH", f"{API_PREFIX}/dashboards/{{dashboard_id}}"),
    ("DELETE", f"{API_PREFIX}/dashboards/{{dashboard_id}}"),
    # Recibirlo por correo: siempre al suyo.
    ("PUT", f"{API_PREFIX}/dashboards/{{dashboard_id}}/schedule"),
    ("POST", f"{API_PREFIX}/dashboards/{{dashboard_id}}/schedule/send"),
    ("DELETE", f"{API_PREFIX}/dashboards/{{dashboard_id}}/schedule"),
    # Solo API key con alcance `embed`: una sesión de usuario no sirve.
    ("POST", f"{API_PREFIX}/embed/sessions"),
}
DATASOURCE = f"{API_PREFIX}/datasources/{{datasource_id}}"
USER_WRITES |= {
    # Diagramas personales y comentarios, sobre fuentes a las que el usuario tiene acceso.
    ("POST", f"{DATASOURCE}/diagrams"),
    ("PATCH", f"{DATASOURCE}/diagrams/{{diagram_id}}"),
    ("DELETE", f"{DATASOURCE}/diagrams/{{diagram_id}}"),
    ("POST", f"{DATASOURCE}/comments"),
    ("POST", f"{DATASOURCE}/comments/{{comment_id}}/replies"),
    ("POST", f"{DATASOURCE}/comments/{{comment_id}}/resolve"),
    ("POST", f"{DATASOURCE}/comments/{{comment_id}}/reopen"),
    # La vista previa solo lee, con los permisos del usuario.
    ("POST", f"{DATASOURCE}/preview"),
}


def test_toda_escritura_fuera_de_la_lista_exige_administrador() -> None:
    application = create_app()
    application.dependency_overrides[get_current_user] = lambda: User(
        email="u@b.co", is_admin=False
    )
    client = TestClient(application, raise_server_exceptions=False)
    abiertas = []
    checked = []
    for path, operations in application.openapi()["paths"].items():
        for method in operations:
            key = (method.upper(), path)
            if method == "get" or key in PUBLIC or key in USER_WRITES:
                continue
            url = path
            while "{" in url:
                inicio, fin = url.index("{"), url.index("}")
                url = f"{url[:inicio]}{uuid.uuid4()}{url[fin + 1 :]}"
            if client.request(method.upper(), url).status_code != 403:
                abiertas.append(key)
            checked.append(key)
    assert abiertas == []
    assert ("POST", f"{API_PREFIX}/providers") in checked
    assert ("PUT", f"{API_PREFIX}/providers/routing") in checked
