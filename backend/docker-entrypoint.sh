#!/bin/sh
# Prepara el volumen de datos, aplica las migraciones y arranca el comando del
# contenedor (docs/adr/0008-imagen-unica-con-sqlite.md).
set -eu

DATA_DIR="${ASKYOURDATA_DATA_DIR:-/data}"
mkdir -p "$DATA_DIR"

# Una variable vacía (`ASKYOURDATA_DATABASE_URL=` en .env) reemplaza el valor de la imagen:
# cuenta como no definida y se usa SQLite en el volumen.
if [ -z "${ASKYOURDATA_DATABASE_URL:-}" ]; then
    export ASKYOURDATA_DATABASE_URL="sqlite:///$DATA_DIR/askyourdata.db"
fi

# Llave de cifrado de credenciales. Si no viene del entorno, se genera una vez
# y se guarda en el volumen, para que las credenciales sobrevivan a reinicios.
if [ -z "${ASKYOURDATA_SECRET_KEY:-}" ]; then
    KEY_FILE="$DATA_DIR/secret.key"
    if [ ! -s "$KEY_FILE" ]; then
        (
            umask 077
            python -c "import base64, os; print(base64.urlsafe_b64encode(os.urandom(32)).decode())" \
                > "$KEY_FILE.tmp"
        )
        mv "$KEY_FILE.tmp" "$KEY_FILE"
        echo "askyourdata: se generó la llave de cifrado en $KEY_FILE." \
            "En producción define ASKYOURDATA_SECRET_KEY desde tu gestor de secretos." >&2
    fi
    ASKYOURDATA_SECRET_KEY="$(cat "$KEY_FILE")"
    export ASKYOURDATA_SECRET_KEY
fi

alembic upgrade head

# Demo opcional: por defecto no se crea nada; el usuario la elige desde la API/interfaz
# (GET/POST /api/v1/demos, ADR 0011). Para despliegues automáticos, ASKYOURDATA_DEMO=true
# (o ventas) carga «Ventas» y ASKYOURDATA_DEMO=omnicanal carga «Comercio omnicanal»,
# solo la primera vez. El generador va en la imagen: no usa internet.
case "$(printf '%s' "${ASKYOURDATA_DEMO:-}" | tr 'A-Z' 'a-z')" in
    1|true|yes|on|ventas|omnicanal)
        python -m app.demo.bootstrap >&2
        ;;
esac

exec "$@"
