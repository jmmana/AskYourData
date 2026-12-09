# askyourdata (Python)

Cliente oficial de [AskYourData](https://github.com/jmmana/AskYourData) para tu backend: chat, streaming SSE tipado y tokens de sesión para el chat embebido.

```bash
pip install --pre askyourdata   # 0.1.0b1 es una versión beta
```

```python
import os
from askyourdata import AskYourData, EndUser

client = AskYourData(
    base_url="https://askyourdata.tuempresa.com", api_key=os.environ["ASKYOURDATA_API_KEY"]
)
user = EndUser(id="u-123", role="gerente_sucursal", attributes={"sucursales": [1, 2]})

turn = client.chat("¿Cuánto vendí?", datasource="ventas", user=user)
if turn.needs_clarification:
    turn = client.chat("Este mes", conversation_id=turn.conversation_id, user=user)
print(turn.answer, turn.sql.sql)
```

Streaming:

```python
for event in client.chat_stream("¿Cuánto vendí este mes?", datasource="ventas", user=user):
    if event.type == "answer.delta":
        print(event.data.text, end="")
```

Token de sesión para el widget (desde tu backend, nunca desde el navegador):

```python
session = client.create_embed_session(
    datasource="ventas", origin="https://portal.tuempresa.com", user=user
)
return {"token": session.token}
```

- `chat()` devuelve un `Turn`; `status` es `answered`, `needs_clarification`, `rejected` o `error`.
- Los errores HTTP lanzan `AskYourDataError` (`status_code`, `code`, `message`).
- Una respuesta de aclaración recuerda la fuente: el segundo `chat()` no necesita `datasource`.
- `askyourdata/_generated.py` se genera desde `docs/openapi/v1.json` (`node sdks/scripts/generate.mjs`); no lo edites.

Desarrollo: `pip install -e ".[dev]"`, `pytest`, `ruff check .`, `mypy askyourdata`.
