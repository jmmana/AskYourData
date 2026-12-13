# SDKs de AskYourData

Clientes oficiales para tu backend, en beta, publicados juntos con la misma versión y con Trusted Publishing. Las primeras betas salieron el 2026-12-10; cada registro muestra la última.

| Paquete | Primera beta | Carpeta | Registro | Guía |
|---|---|---|---|---|
| `askyourdata` | `0.1.0b1` | [`python/`](python/) | [PyPI](https://pypi.org/project/askyourdata/) | [README](python/README.md) |
| `@askyourdata/client` | `0.1.0-beta.1` | [`typescript/`](typescript/) | [npm](https://www.npmjs.com/package/@askyourdata/client) | [README](typescript/README.md) |
| `AskYourData` | `0.1.0-beta.1` | [`dotnet/`](dotnet/) | [NuGet](https://www.nuget.org/packages/AskYourData) | [README](dotnet/README.md) |

Cada SDK ofrece lo mismo: chat con aclaraciones, streaming SSE tipado, errores tipados con el código de la API y emisión de tokens de sesión para el chat embebido. Las guías de cada uno (instalación, inicio rápido, streaming, errores, autenticación con keys `ayd_` y compatibilidad) están en los README de la tabla; la guía de integración completa es [INTEGRACION.md](../docs/INTEGRACION.md).

## Capas

Python y TypeScript tienen dos capas:

- **Generada** desde [`docs/openapi/v1.json`](../docs/openapi/v1.json): los modelos de toda la API (`python/askyourdata/_generated.py`, `typescript/src/generated/types.ts`). Se regeneran con `node sdks/scripts/generate.mjs` (sin dependencias); `--check` falla si están desactualizados, y es lo que corre el CI.
- **Escrita a mano**: el cliente de chat (`chat`, `chat_stream`, `cancel`), los eventos SSE tipados y el ayudante de tokens de sesión (`create_embed_session`). El contrato OpenAPI no describe el stream ni la respuesta de `POST /chat`; se documentan en [FLUJO_CONVERSACIONAL.md](../docs/FLUJO_CONVERSACIONAL.md#eventos-de-streaming) y [INTEGRACION.md](../docs/INTEGRACION.md#sin-streaming).

El SDK de .NET está escrito a mano completo (`dotnet/src/AskYourData`), sin dependencias fuera de la biblioteca base.

Cuando cambie `docs/openapi/v1.json`, regenera y commitea. Las pruebas `test_demo.py` y `demo.test.ts` corren contra una instancia real si defines `ASKYOURDATA_DEMO_URL` y `ASKYOURDATA_DEMO_API_KEY`.

## Publicación

Los workflows `.github/workflows/sdks.yml` y `ci-sdk-dotnet.yml` regeneran, prueban y empaquetan los SDKs en cada PR; no publican. La publicación vive en `.github/workflows/publish-sdks.yml` y se dispara con un tag `sdk-v*`. Configuración de los registros, cómo cortar una versión, cómo verificarla y qué hacer si falla: [docs/RELEASING-SDKS.md](../docs/RELEASING-SDKS.md) (en inglés).
