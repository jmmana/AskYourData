"""Verificación en dos pasos (TOTP, RFC 6238) para quien entra con contraseña.

Además de la contraseña se pide el código de 6 dígitos de una app autenticadora, o uno de los
códigos de recuperación, que sirven una sola vez. Entrar con Google o Microsoft no lo pide: allí
el segundo paso lo pone el proveedor.

Quien perdió el teléfono y los códigos: un administrador lo quita desde Usuarios. Si es el único
administrador, quien tiene acceso al servidor: `python -m app.security.two_factor correo`.
"""

import base64
import hashlib
import hmac
import json
import secrets
import sys
import time
from dataclasses import dataclass
from typing import Any, cast

from cryptography.hazmat.primitives.hashes import SHA1
from cryptography.hazmat.primitives.twofactor.totp import TOTP
from sqlalchemy import CursorResult, select, update
from sqlalchemy.orm import Session

from app.db.models import TwoFactor, User
from app.db.session import get_engine
from app.security.auth import AuthError, LoginThrottle, normalize_email
from app.security.crypto import decrypt, encrypt

ISSUER = "AskYourData"
STEP_SECONDS = 30
DIGITS = 6
SECRET_BYTES = 20
RECOVERY_CODES = 8
_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"  # sin 0, o, 1, l, i: se copian a mano


@dataclass(frozen=True)
class Enrollment:
    """Lo que se muestra una vez para agregar la cuenta a la app autenticadora."""

    secret: str
    uri: str


def _totp(secret: bytes) -> TOTP:
    # SHA-1 y 6 dígitos: lo único que aceptan todas las apps, incluida Google Authenticator.
    return TOTP(secret, DIGITS, SHA1(), STEP_SECONDS)  # noqa: S303


def _normalize(code: str) -> str:
    return "".join(c for c in code.lower() if c.isalnum())


def _hash(code: str) -> str:
    return hashlib.sha256(_normalize(code).encode()).hexdigest()


def _load(found: TwoFactor) -> tuple[bytes, list[str]]:
    data = json.loads(decrypt(found.data_encrypted))
    return base64.b32decode(data["secret"]), list(data["recovery"])


def _dump(secret: bytes, recovery: list[str]) -> bytes:
    return encrypt(json.dumps({"secret": base64.b32encode(secret).decode(), "recovery": recovery}))


def is_enabled(session: Session, user: User) -> bool:
    found = session.get(TwoFactor, user.id)
    return found is not None and found.enabled


def recovery_left(session: Session, user: User) -> int:
    found = session.get(TwoFactor, user.id)
    return len(_load(found)[1]) if found is not None and found.enabled else 0


def start(session: Session, user: User) -> Enrollment:
    """Secreto nuevo, todavía sin activar: falta comprobar que la app quedó bien configurada."""
    found = session.get(TwoFactor, user.id)
    if found is not None and found.enabled:
        raise AuthError(409, "two_factor_enabled", "La verificación en dos pasos ya está activa.")
    secret = secrets.token_bytes(SECRET_BYTES)
    if found is None:
        session.add(TwoFactor(user_id=user.id, data_encrypted=_dump(secret, [])))
    else:
        found.data_encrypted = _dump(secret, [])
        found.last_counter = 0
    session.commit()
    uri = _totp(secret).get_provisioning_uri(user.email, ISSUER)
    return Enrollment(base64.b32encode(secret).decode(), uri)


def enable(session: Session, throttle: LoginThrottle, user: User, code: str) -> list[str]:
    """Activa con el primer código de la app. Devuelve los códigos de recuperación, una sola vez."""
    found = session.get(TwoFactor, user.id)
    if found is None or found.enabled:
        raise AuthError(409, "two_factor_not_started", "Empieza de nuevo la activación.")
    _verify(session, throttle, user, found, code)
    secret, _ = _load(found)
    codes = [_recovery_code() for _ in range(RECOVERY_CODES)]
    found.data_encrypted = _dump(secret, [_hash(c) for c in codes])
    found.enabled = True
    session.commit()
    return codes


def disable(session: Session, throttle: LoginThrottle, user: User, code: str) -> None:
    found = session.get(TwoFactor, user.id)
    if found is None or not found.enabled:
        return
    _verify(session, throttle, user, found, code)
    remove(session, user)


def remove(session: Session, user: User) -> bool:
    """Quita los dos pasos sin pedir código. Solo para administradores y la línea de comandos."""
    found = session.get(TwoFactor, user.id)
    if found is None:
        return False
    session.delete(found)
    session.commit()
    return True


def check_login(session: Session, throttle: LoginThrottle, user: User, code: str | None) -> None:
    """Segundo paso de la entrada; se llama con la contraseña ya comprobada."""
    found = session.get(TwoFactor, user.id)
    if found is None or not found.enabled:
        return
    if code is None or not code.strip():
        raise AuthError(401, "two_factor_required", "Escribe el código de tu app autenticadora.")
    try:
        _verify(session, throttle, user, found, code)
    except AuthError as exc:
        if exc.status_code != 403:
            raise
        raise AuthError(401, exc.code, exc.message) from exc


def _verify(
    session: Session, throttle: LoginThrottle, user: User, found: TwoFactor, code: str
) -> None:
    # Cuenta aparte de la contraseña: acertarla borra sus intentos, y quien la sabe podría así
    # probar códigos sin límite.
    key = f"two-factor:{user.id}"
    wait = throttle.acquire(session, key)
    if wait:
        raise AuthError(
            429, "too_many_attempts", f"Demasiados intentos fallidos. Reintenta en {wait} s."
        )
    if not (_use_totp(session, found, code) or _use_recovery(session, found, code)):
        raise AuthError(403, "invalid_code", "El código no es correcto o ya se usó.")
    throttle.reset(session, key)


def _use_totp(session: Session, found: TwoFactor, code: str) -> bool:
    sent = _normalize(code)
    if len(sent) != DIGITS:
        return False
    totp = _totp(_load(found)[0])
    current = int(time.time()) // STEP_SECONDS
    # Un intervalo de margen a cada lado por si el reloj del teléfono no coincide.
    for counter in (current, current - 1, current + 1):
        expected = totp.generate(counter * STEP_SECONDS).decode()
        if hmac.compare_digest(expected.encode(), sent.encode()):
            # En una sola instrucción: de dos peticiones con el mismo código entra una.
            return _changed(
                session,
                update(TwoFactor)
                .where(TwoFactor.user_id == found.user_id, TwoFactor.last_counter < counter)
                .values(last_counter=counter),
            )
    return False


def _use_recovery(session: Session, found: TwoFactor, code: str) -> bool:
    secret, recovery = _load(found)
    used = _hash(code)
    if used not in recovery:
        return False
    before = found.data_encrypted
    return _changed(
        session,
        update(TwoFactor)
        .where(TwoFactor.user_id == found.user_id, TwoFactor.data_encrypted == before)
        .values(data_encrypted=_dump(secret, [h for h in recovery if h != used])),
    )


def _changed(session: Session, statement: Any) -> bool:
    done = cast(CursorResult[Any], session.execute(statement)).rowcount == 1
    session.commit()
    return done


def _recovery_code() -> str:
    letters = "".join(secrets.choice(_ALPHABET) for _ in range(12))
    return f"{letters[:4]}-{letters[4:8]}-{letters[8:]}"


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("Uso: python -m app.security.two_factor correo", file=sys.stderr)
        return 2
    with Session(get_engine()) as session:
        user = session.scalar(select(User).where(User.email == normalize_email(argv[0])))
        if user is None:
            print("No hay ningún usuario con ese correo.", file=sys.stderr)
            return 1
        removed = remove(session, user)
    print("Verificación en dos pasos quitada." if removed else "Ese usuario no la tenía activa.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
