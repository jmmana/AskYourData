#!/bin/sh
# Prepara el volumen de datos, aplica las migraciones y arranca el comando del
# contenedor (docs/adr/0008-imagen-unica-con-sqlite.md).
set -eu

DATA_DIR="${ASKYOURDATA_DATA_DIR:-/data}"
mkdir -p "$DATA_DIR"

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

# Base de demostración «Ventas» y su fuente, solo la primera vez.
# ASKYOURDATA_DEMO=0 (o false, no, off) la desactiva.
case "$(printf '%s' "${ASKYOURDATA_DEMO:-true}" | tr 'A-Z' 'a-z')" in
    0|false|no|off) ;;
    *)
        DEMO_DB="$DATA_DIR/demo/ventas.db"
        if [ ! -f "$DEMO_DB" ]; then
            mkdir -p "$DATA_DIR/demo"
            python -m app.demo.seed --out "$DEMO_DB.tmp" > /dev/null
            mv "$DEMO_DB.tmp" "$DEMO_DB"
            echo "askyourdata: base de demostración creada en $DEMO_DB" >&2
        fi
        python -m app.demo.bootstrap >&2
        ;;
esac

exec "$@"
