"""Configuración del entorno (variables `ASKYOURDATA_*`)."""

import uuid
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Una variable vacía cuenta como no definida: ASKYOURDATA_SECRET_KEY="" no es una llave.
    model_config = SettingsConfigDict(
        env_prefix="ASKYOURDATA_",
        extra="ignore",
        env_ignore_empty=True,
        hide_input_in_errors=True,  # el error se registra al arrancar y traería los secretos
    )

    database_url: str = "sqlite:///./askyourdata.db"
    secret_key: SecretStr | None = None
    secret_key_previous: SecretStr | None = None
    config: Path | None = None
    chat_timeout_seconds: float = Field(default=120, gt=0, le=600)
    env: Literal["development", "test", "production"] = "development"
    # Observabilidad (docs/OBSERVABILIDAD.md). Sin endpoint OTLP no se exportan trazas.
    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "json"
    otel_endpoint: str | None = None
    otel_service_name: str = "askyourdata"
    # Sin token `/metrics` responde 404; con token exige `Authorization: Bearer <token>`.
    metrics_token: SecretStr | None = None
    # Dirección con la que llega el navegador. Obligatoria para entrar con Google o Microsoft.
    public_url: str | None = None
    # Entrar con OpenID Connect (docs/SEGURIDAD.md). Un proveedor sin sus datos no se ofrece.
    oidc_google_client_id: str | None = None
    oidc_google_client_secret: SecretStr | None = None
    oidc_microsoft_tenant_id: uuid.UUID | None = None
    oidc_microsoft_client_id: str | None = None
    oidc_microsoft_client_secret: SecretStr | None = None
    oidc_issuer: str | None = None
    oidc_name: str = "SSO"
    oidc_client_id: str | None = None
    oidc_client_secret: SecretStr | None = None
    # Correo saliente (docs/DESPLIEGUE.md#correo). Sin servidor no se envía nada.
    smtp_host: str | None = None
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_security: Literal["starttls", "tls", "none"] = "starttls"
    smtp_username: str | None = None
    smtp_password: SecretStr | None = None
    mail_from: str | None = None

    @model_validator(mode="after")
    def _oidc_completo(self) -> Self:
        """A medias, el botón no saldría y no se sabría por qué: mejor fallar al arrancar."""
        groups = {
            "OIDC_GOOGLE": ("oidc_google_client_id", "oidc_google_client_secret"),
            "OIDC_MICROSOFT": (
                "oidc_microsoft_tenant_id",
                "oidc_microsoft_client_id",
                "oidc_microsoft_client_secret",
            ),
            "OIDC": ("oidc_issuer", "oidc_client_id", "oidc_client_secret"),
        }
        for prefix, names in groups.items():
            missing = [f"ASKYOURDATA_{n.upper()}" for n in names if getattr(self, n) is None]
            if len(missing) == len(names):
                continue
            if self.public_url is None:
                missing.append("ASKYOURDATA_PUBLIC_URL")
            if missing:
                raise ValueError(f"ASKYOURDATA_{prefix}_*: falta {', '.join(missing)}")
        return self

    @model_validator(mode="after")
    def _smtp_completo(self) -> Self:
        if self.smtp_host is None:
            return self
        required = {"MAIL_FROM": self.mail_from, "PUBLIC_URL": self.public_url}
        missing = [f"ASKYOURDATA_{name}" for name, value in required.items() if value is None]
        if (self.smtp_username is None) != (self.smtp_password is None):
            missing.append("ASKYOURDATA_SMTP_USERNAME y ASKYOURDATA_SMTP_PASSWORD van juntas")
        if self.smtp_username is not None and self.smtp_security == "none":
            raise ValueError(
                "ASKYOURDATA_SMTP_SECURITY=none enviaría la contraseña del correo sin cifrar"
            )
        if missing:
            raise ValueError(f"ASKYOURDATA_SMTP_HOST: falta {', '.join(missing)}")
        return self

    @model_validator(mode="after")
    def _secret_key_en_produccion(self) -> Self:
        if self.env == "production" and self.secret_key is None:
            raise ValueError(
                "ASKYOURDATA_SECRET_KEY es obligatoria cuando ASKYOURDATA_ENV=production"
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
