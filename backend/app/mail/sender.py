"""Correo saliente por SMTP (docs/DESPLIEGUE.md#correo)."""

import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formatdate, make_msgid, parseaddr

from app.settings.env import Settings, get_settings

TIMEOUT_SECONDS = 20


class MailError(Exception):
    """No se pudo entregar el correo al servidor. El mensaje no trae destinatarios ni claves."""


def mail_enabled(settings: Settings | None = None) -> bool:
    return (settings or get_settings()).smtp_host is not None


def send_mail(
    to: str, subject: str, text: str, html: str | None = None, settings: Settings | None = None
) -> None:
    """Entrega un correo al servidor SMTP. Bloquea: se llama fuera del hilo de eventos."""
    settings = settings or get_settings()
    if settings.smtp_host is None or settings.mail_from is None:
        raise MailError("El correo no está configurado")
    message = _message(settings.mail_from, to, subject, text, html)
    try:
        with _connect(settings, settings.smtp_host) as server:
            if settings.smtp_username is not None and settings.smtp_password is not None:
                server.login(settings.smtp_username, settings.smtp_password.get_secret_value())
            server.send_message(message)
    except (smtplib.SMTPException, OSError) as exc:
        # Solo la clase: el texto del servidor puede repetir la dirección o las credenciales.
        raise MailError(f"El servidor de correo falló ({type(exc).__name__})") from exc


def _message(sender: str, to: str, subject: str, text: str, html: str | None) -> EmailMessage:
    message = EmailMessage()
    message["From"] = sender
    message["To"] = to
    # El asunto puede llevar un nombre escrito por alguien: sin saltos no agrega cabeceras.
    message["Subject"] = " ".join(subject.split())
    message["Date"] = formatdate(localtime=False)
    message["Message-ID"] = make_msgid(domain=parseaddr(sender)[1].rpartition("@")[2] or None)
    message["Auto-Submitted"] = "auto-generated"  # nadie responde «estoy de vacaciones»
    message.set_content(text)
    if html is not None:
        message.add_alternative(html, subtype="html")
    return message


def _connect(settings: Settings, host: str) -> smtplib.SMTP:
    context = ssl.create_default_context()
    if settings.smtp_security == "tls":
        return smtplib.SMTP_SSL(host, settings.smtp_port, timeout=TIMEOUT_SECONDS, context=context)
    server = smtplib.SMTP(host, settings.smtp_port, timeout=TIMEOUT_SECONDS)
    if settings.smtp_security == "starttls":
        try:
            server.starttls(context=context)
        except BaseException:
            server.close()
            raise
    return server
