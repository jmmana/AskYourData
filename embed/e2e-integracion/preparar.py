"""Prepara AskYourData para la prueba E2E de integración: demo, proveedor simulado y API key.

Se ejecuta con el entorno de `backend/`. Deja en la carpeta recibida `api_key`, `datasource` y
`sucursales.json` (nombre de cada sucursal por id, para comprobar qué ve cada usuario).
"""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Datasource, Provider
from app.db.session import get_engine
from app.demo.bootstrap import DEMO_NAME, demo_db_path

PLAN = {
    "intent": "metric",
    "reasoning": "Ventas netas por sucursal.",
    "metric": "ventas_netas",
    "dimensions": ["sucursales.nombre"],
    "period_text": "últimos 12 meses",
}


def main(folder: Path, origin: str) -> None:
    with Session(get_engine()) as session:
        datasource = session.scalars(select(Datasource).where(Datasource.name == DEMO_NAME)).one()
        datasource_id = str(datasource.id)
        session.add(
            Provider(
                name="simulado",
                kind="fake",
                model="fake-1",
                is_default=True,
                config={"responses": [json.dumps(PLAN), "Listo."]},
            )
        )
        session.commit()
    command = ["askyourdata", "keys", "create", "--name", "E2E", "--scopes", "embed"]
    command += ["--datasource", datasource_id, "--roles", "gerente_sucursal", "--origin", origin]
    key = subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
    with sqlite3.connect(demo_db_path()) as demo:
        names = dict(demo.execute("SELECT id, nombre FROM sucursales"))
    (folder / "api_key").write_text(key)
    (folder / "datasource").write_text(datasource_id)
    (folder / "sucursales.json").write_text(json.dumps(names))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
