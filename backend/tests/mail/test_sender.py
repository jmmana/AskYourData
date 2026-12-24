import pytest
from pydantic import ValidationError

from app.mail.sender import MailError, mail_enabled, send_mail
from app.settings.env import Settings
from tests.mail.smtp_server import smtp_server

BASE = {"mail_from": "AskYourData <avisos@example.com>", "public_url": "https://datos.example.com"}


def _settings(port: int = 587, **extra: object) -> Settings:
    values = {"smtp_host": "127.0.0.1", "smtp_port": port, "smtp_security": "none", **BASE}
    return Settings(**(values | extra))  # type: ignore[arg-type]


def test_entrega_el_texto_y_el_html() -> None:
    with smtp_server() as server:
        send_mail(
            "ana@example.com",
            "Señal\r\nBcc: x@y.z",
            "Año nuevo",
            "<b>Año</b>",
            _settings(server.port),
        )
    (message,) = server.messages
    assert message["To"] == "ana@example.com"
    # Un salto de línea en el asunto no puede agregar destinatarios.
    assert message["Subject"] == "Señal Bcc: x@y.z"
    assert message["Bcc"] is None
    text, html = message.get_body(("plain",)), message.get_body(("html",))
    assert text is not None and text.get_content().strip() == "Año nuevo"
    assert html is not None and html.get_content().strip() == "<b>Año</b>"


def test_un_fallo_no_repite_la_direccion() -> None:
    with smtp_server() as server:
        server.reject = True
        with pytest.raises(MailError) as caught:
            send_mail("ana@example.com", "Hola", "Texto", settings=_settings(server.port))
    assert "ana@example.com" not in str(caught.value)


def test_exigir_starttls_no_cae_a_texto_plano() -> None:
    with smtp_server() as server:
        settings = _settings(server.port, smtp_security="starttls")
        with pytest.raises(MailError):
            send_mail("ana@example.com", "Hola", "Texto", settings=settings)
    assert server.messages == []


def test_sin_servidor_no_envia() -> None:
    settings = Settings(smtp_host=None)
    assert not mail_enabled(settings)
    with pytest.raises(MailError):
        send_mail("ana@example.com", "Hola", "Texto", settings=settings)


@pytest.mark.parametrize(
    ("extra", "names"),
    [
        ({"mail_from": None}, "ASKYOURDATA_MAIL_FROM"),
        ({"public_url": None}, "ASKYOURDATA_PUBLIC_URL"),
        ({"smtp_username": "ana", "smtp_security": "tls"}, "ASKYOURDATA_SMTP_PASSWORD"),
        ({"smtp_username": "ana", "smtp_password": "clave-de-prueba"}, "SMTP_SECURITY=none"),
    ],
)
def test_a_medias_no_arranca(extra: dict[str, object], names: str) -> None:
    with pytest.raises(ValidationError, match=names):
        _settings(**extra)
