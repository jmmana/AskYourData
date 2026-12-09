# @chatwithdata/client

Cliente oficial de [ChatWithData](https://github.com/jmmana/ChatWithData) para tu backend (Node 18+): chat, streaming SSE tipado y tokens de sesión para el chat embebido.

```bash
npm install @chatwithdata/client
```

```ts
import { ChatWithData } from "@chatwithdata/client";

const client = new ChatWithData({ baseUrl: "https://chatwithdata.tuempresa.com", apiKey: process.env.CHATWITHDATA_API_KEY! });
const user = { id: "u-123", role: "gerente_sucursal", attributes: { sucursales: [1, 2] } };

for await (const event of client.chatStream({ datasource: "ventas", message: "¿Cuánto vendí este mes?", user })) {
  if (event.type === "answer.delta") process.stdout.write(event.data.text);
}

let turn = await client.chat({ datasource: "ventas", message: "¿Cuánto vendí?", user });
if (turn.status === "needs_clarification") {
  turn = await client.chat({ message: "Este mes", conversationId: turn.conversation_id, user });
}
```

Token de sesión para el widget (desde tu backend, nunca desde el navegador):

```ts
const { token } = await client.createEmbedSession({
  datasource: "ventas",
  origin: "https://portal.tuempresa.com",
  user,
});
```

- Los errores HTTP lanzan `ChatWithDataError` (`status`, `code`, `message`).
- Una respuesta de aclaración recuerda la fuente: el segundo `chat()` no necesita `datasource`.
- `src/generated/types.ts` se genera desde `docs/openapi/v1.json` (`node sdks/scripts/generate.mjs`); no lo edites.

Desarrollo: `pnpm install`, `pnpm run lint`, `pnpm run test`, `pnpm run build`.
