<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
  <img alt="AskYourData" src="docs/assets/logo-light.svg" width="380">
</picture>

### Pregúntale a tu base de datos como le preguntarías a tu mejor analista.

AskYourData es un chat de IA que **razona tu pregunta, te pide lo que falta y escribe SQL seguro** sobre tu propia base de datos, con el proveedor de IA que tú elijas. Es para equipos que quieren respuestas sin darle a un modelo acceso libre a sus datos, y para desarrolladores que quieren integrar ese chat en su propio producto.

<!-- Header buttons, download cards and the last sections: drawn every hour by .github/workflows/showcase.yml, following https://github.com/jmmana/.github/blob/main/STANDARD.md -->
<a href="https://github.com/jmmana/AskYourData/tree/main/docs"><img alt="Documentación" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/button-docs-es.svg" height="36"></a>
<a href="https://github.com/jmmana/AskYourData/releases/latest"><img alt="Versiones" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/button-releases-es.svg" height="36"></a>

<a href="#descargas"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jmmana/AskYourData/badges/total-dark-es.svg"><img alt="Descargas totales en PyPI, npm y NuGet" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/total-light-es.svg"></picture></a>

<a href="https://pepy.tech/projects/askyourdata"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jmmana/AskYourData/badges/pypi-dark-es.svg"><img alt="Descargas de PyPI" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/pypi-light-es.svg"></picture></a>
<a href="https://npm-stat.com/charts.html?package=@askyourdata/client&amp;from=2026-12-10"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jmmana/AskYourData/badges/npm-dark-es.svg"><img alt="Descargas de npm" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/npm-light-es.svg"></picture></a>
<a href="https://www.nuget.org/packages/AskYourData"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jmmana/AskYourData/badges/nuget-dark-es.svg"><img alt="Descargas de NuGet" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/nuget-light-es.svg"></picture></a>

[![CI](https://github.com/jmmana/AskYourData/actions/workflows/ci.yml/badge.svg)](https://github.com/jmmana/AskYourData/actions/workflows/ci.yml)
[![Licencia](https://img.shields.io/badge/licencia-Apache--2.0-3B82F6)](LICENSE)
[![Versión](https://img.shields.io/github/v/release/jmmana/AskYourData?color=8B5CF6&label=versi%C3%B3n)](https://github.com/jmmana/AskYourData/releases/latest)
[![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](docs/ARQUITECTURA.md)
[![Seguridad SQL](https://img.shields.io/badge/seguridad%20SQL-sqlguardllm-10B981)](https://github.com/jmmana/sqlguardllm)

[English](README.md) · **Español**

**[Documentación](docs/README.md)** · **[Inicio rápido](#pruébalo-en-60-segundos)** · **[Intégralo en tu app](#intégralo-en-tu-app)** · **[Modelo de seguridad](docs/SEGURIDAD.md)** · **[API](docs/API.md)** · **[Roadmap](docs/ROADMAP.md)**

<img src="docs/assets/hero.svg" alt="Conversación en AskYourData: el usuario pregunta cuánto vendió, AskYourData pregunta el período, el usuario responde este mes y AskYourData muestra el SQL validado y el total de ventas" width="100%">

</div>

> [!NOTE]
> **La v1.4.1 está publicada; los SDKs están en beta.** La app es usable de punta a punta ([Estado del proyecto](#estado-del-proyecto)). Los tres SDKs salieron por primera vez el 2026-12-10 como `0.1.0b1` / `0.1.0-beta.1`; los registros muestran la última beta. No hay imagen de Docker publicada: clona el repositorio y Compose la construye.

## Por qué existe

Un gerente pregunta *«¿cuánto vendimos?»* y la respuesta tarda días, porque depende de alguien que sepa SQL y conozca la base. Las herramientas de *text-to-SQL* prometen resolverlo, pero **adivinan**: si no dices el período inventan uno, si confunden una columna te dan un número equivocado con total seguridad, y ejecutan lo que el modelo escriba.

| Pregunta | Una herramienta de text-to-SQL común | AskYourData |
|---|---|---|
| *«¿Cuánto vendí?»* (sin período) | Elige un período y responde | Pregunta *«¿De qué período?»* con opciones de un clic y muestra lo que entendió |
| *«Este mes»* | El modelo calcula las fechas | Las calcula código determinista, con tu zona horaria y tu calendario fiscal |
| «Ventas netas» | Lo que el modelo decida que significa | La métrica que definiste una vez en el catálogo, calculada siempre igual |
| El modelo escribe un `DELETE` dentro de un CTE | Lo ejecuta, o lo bloquea de casualidad | Rechazado: el SQL se verifica sobre todo el árbol sintáctico |
| Un gerente de sucursal pregunta por todas | Ve todas las sucursales | El filtro del rol se inyecta en el SQL y el modelo nunca lo decide |
| El modelo devuelve una cifra desfigurada | La lees como cierta | La respuesta se contrasta con el resultado; si no coincide, se usa una plantilla local |

Tres ideas guían el diseño ([ADR 0001](docs/adr/0001-la-ia-propone-el-motor-dispone.md)):

1. **Preguntar antes de adivinar.** Si falta el período, la métrica es ambigua o hay dos tiendas «Bogotá», pregunta. Siempre ves el razonamiento: qué métrica, qué fechas, qué tabla.
2. **La IA propone, el motor dispone.** El modelo entiende la intención y devuelve un plan estructurado. Las fechas las calcula código determinista. El SQL de tus métricas lo arma el motor desde tu catálogo. Y **todo** SQL, venga de donde venga, pasa por un guardián que no se deja convencer.
3. **Tu IA, tu base, tus reglas.** Claude, ChatGPT, Gemini, DeepSeek, Qwen o un modelo local. Tú decides qué ve el modelo, qué ve cada rol y qué se audita.

## Pruébalo en 60 segundos

Necesitas Docker. La imagen se construye desde este repositorio, así que la primera vez tarda unos minutos.

```bash
git clone https://github.com/jmmana/AskYourData && cd AskYourData
cp .env.example .env
echo "ASKYOURDATA_ADMIN_EMAIL=tu@correo.com" >> .env
echo "ASKYOURDATA_ADMIN_PASSWORD=una-clave-larga" >> .env
docker compose up --build -d --wait
curl -s http://localhost:8080/api/v1/health
```

```json
{"status":"ok","version":"1.4.1"}
```

Abre <http://localhost:8080> e inicia sesión con ese correo y esa clave. La primera vez, como administrador, verás **«¿Cargar datos de ejemplo?»**: elige **Ventas (demo)** (7 tablas) o **Comercio omnicanal (demo)** (26 tablas) y pulsa cargar. Tarda unos segundos, no usa internet (los datos ficticios se generan en tu servidor) y crea la fuente con su modelo semántico y sus roles. ¿Prefieres un script o un despliegue sin intervención? Usa `POST /api/v1/demos/omnicanal` o fija `ASKYOURDATA_DEMO=true|ventas|omnicanal` en `.env` (vacío = sin demo). Para responder necesita un proveedor de IA: añade uno en **Proveedores** (Claude, ChatGPT, Gemini, Ollama…) y pregunta *«¿Cuánto vendí?»*; el agente pide el período y respondes *«Este mes»*. Los SDKs no incluyen la demo: vive en la imagen del servidor. Más en la [guía de la demo](docs/DEMO.md).

¿Sin clave de un proveedor? Ejecuta [Ollama](https://ollama.com) en tu máquina (`ollama pull qwen2.5:7b`) y añádelo con la URL `http://host.docker.internal:11434`. Compose también trae perfiles para PostgreSQL, un Ollama incluido y observabilidad; mira el encabezado de [`docker-compose.yml`](docker-compose.yml).

Lo mismo sin el navegador, como lo haría tu backend. Este es el script exacto que se ejecutó contra una instancia local, con `qwen2.5:7b` en Ollama como proveedor (añadido en la interfaz, o con las dos llamadas de abajo):

```bash
export ASKYOURDATA_URL=http://localhost:8080
TOKEN=$(curl -s "$ASKYOURDATA_URL/api/v1/auth/login" -H 'content-type: application/json' \
  -d '{"email":"tu@correo.com","password":"una-clave-larga"}' | jq -r .access_token)
DS=$(curl -s "$ASKYOURDATA_URL/api/v1/datasources" -H "authorization: Bearer $TOKEN" | jq -r '.[0].id')

# Añade el proveedor una vez (sáltalo si lo hiciste en la interfaz) y enruta las tres tareas de IA a él.
PID=$(curl -s "$ASKYOURDATA_URL/api/v1/providers" -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d '{"name":"local","kind":"ollama","model":"qwen2.5:7b","config":{"api_base":"http://host.docker.internal:11434"},"secrets":{},"params":{},"tasks":["planner","sql","answer"]}' | jq -r .id)
curl -s -X PUT "$ASKYOURDATA_URL/api/v1/providers/routing" -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d "{\"tasks\":{\"planner\":\"$PID\",\"sql\":\"$PID\",\"answer\":\"$PID\"},\"fallback\":[]}" > /dev/null

# Una API key es una credencial de servidor. Se muestra una sola vez.
KEY=$(docker compose exec -T askyourdata docker-entrypoint.sh askyourdata keys create \
  --name inicio-rapido --scopes chat --datasource "$DS" --roles gerencia_general | grep '^ayd_')

curl -s "$ASKYOURDATA_URL/api/v1/chat" -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d "{\"message\": \"¿Cuánto vendí este mes?\", \"datasource_id\": \"$DS\", \"user\": {\"id\": \"u-1\", \"role\": \"gerencia_general\"}}" \
  | jq '{status, answer, sql: .sql.sql}'
```

```json
{
  "status": "answered",
  "answer": "En diciembre de 2026 (hasta el 10 de diciembre), vendiste $15,173,699,295 COP. (Período: Diciembre 2026 (al día 10).)",
  "sql": "SELECT STRFTIME('%Y-%m-01', ventas_diarias.fecha) AS periodo, SUM(ventas_diarias.total_ventas) AS valor FROM ventas_diarias WHERE ventas_diarias.fecha >= '2026-12-01' AND ventas_diarias.fecha < '2027-01-01' GROUP BY STRFTIME('%Y-%m-01', ventas_diarias.fecha) ORDER BY periodo ASC LIMIT 1000"
}
```

El texto exacto y las fechas cambian con el modelo y con el día.

## Qué obtienes

| | Capacidad | Dónde vive | Estado |
|---|---|---|---|
| 🧠 | **Razonamiento visible y preguntas de aclaración**: el agente muestra lo que entendió y pregunta cuando falta algo | [`backend/app/agent`](backend/app/agent), [flujo](docs/FLUJO_CONVERSACIONAL.md) | estable |
| 🛡️ | **SQL seguro** con [sqlguardllm](https://github.com/jmmana/sqlguardllm): una sola sentencia de solo lectura, tablas y columnas en lista blanca, funciones prohibidas, límite de filas | [`backend/app/engine/guard.py`](backend/app/engine/guard.py), [seguridad](docs/SEGURIDAD.md) | estable |
| 🔑 | **Roles y filtros por fila** inyectados como tablas derivadas, con atributos del usuario autenticado | [`backend/app/engine/rls.py`](backend/app/engine/rls.py), [ADR 0004](docs/adr/0004-filtro-por-rol-como-tabla-derivada.md) | estable |
| 🗂️ | **Estudio del modelo semántico**: importa DDL, un diccionario en Excel/CSV o el esquema en vivo; explica tu negocio; sugerencias de IA que tú apruebas | [`backend/app/semantic`](backend/app/semantic), [modelo semántico](docs/MODELO_SEMANTICO.md) | estable |
| 📌 | **Preguntas guardadas y tableros**: repite una pregunta, o mira hasta 12 juntas, con los datos de hoy y sin usar IA; los tableros se pueden compartir y cada persona ve solo lo que su rol permite | [API](docs/API.md#preguntas-guardadas), [`frontend/src/features/dashboards`](frontend/src/features/dashboards) | nuevo en 1.1.0 |
| 📐 | **Catálogo de métricas y tablas resumidas**: defines «ventas netas» una vez; el motor usa una tabla resumida cuando responde igual de bien | [`backend/app/engine/catalog.py`](backend/app/engine/catalog.py), [`summary.py`](backend/app/engine/summary.py) | estable |
| 📅 | **Fechas que no fallan**: «este mes», «el trimestre pasado», «marzo de 2025», «Q1», en español e inglés, con tu zona horaria y tu año fiscal | [`backend/app/engine/periods.py`](backend/app/engine/periods.py) | estable |
| 🔌 | **Hub de proveedores de IA** con enrutamiento por tarea y respaldo automático | [`backend/app/llm`](backend/app/llm), [proveedores](docs/PROVEEDORES_IA.md) | estable |
| 🔒 | **Niveles de privacidad** hacia el modelo (`schema`, `aggregates`, `samples`), credenciales cifradas y un registro de auditoría por turno | [`backend/app/security`](backend/app/security), [`backend/app/audit`](backend/app/audit) | estable |
| 🧪 | **Precisión que se mide**: un set de preguntas doradas compara proveedores en exactitud, costo y latencia | [`evals/`](evals/README.md), [`backend/app/eval`](backend/app/eval) | estable |
| 📊 | **Métricas y trazas**: métricas Prometheus y OpenTelemetry | [observabilidad](docs/OBSERVABILIDAD.md), [`observability/`](observability) | estable |
| 🌐 | **API REST** `/api/v1` con contrato OpenAPI publicado y control de cambios incompatibles en CI | [API](docs/API.md), [`docs/openapi/v1.json`](docs/openapi/v1.json) | estable |
| 🧩 | **Chat embebible** `<askyourdata-chat>` y paquete React, con tokens de sesión de corta vida | [`embed/`](embed), [integración](docs/INTEGRACION.md) | estable |
| 📦 | **Un contenedor** con SQLite, más perfiles de Compose y un chart de Helm (probado en `kind`) | [`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml), [`deploy/helm`](deploy/helm) | estable |
| 📝 | **Respuestas ricas**: análisis escrito con cifras verificadas contra los datos (apagado por defecto, `datasource.analysis`), tabla descargable (CSV, XLSX) y visor de SQL | [ADR 0010](docs/adr/0010-analisis-del-resultado.md), [`backend/app/agent/analysis.py`](backend/app/agent/analysis.py) | experimental (análisis apagado por defecto) |
| 👁️ | **Quién puede ver el SQL** se decide por rol y se impone en el backend | [ADR 0012](docs/adr/0012-quien-puede-ver-el-sql.md) | estable |
| 🧰 | **SDKs** de Python, TypeScript y .NET: chat, streaming SSE tipado, tokens de sesión del chat embebido | [`sdks/`](sdks/README.md) | experimental (beta) |
| 🗺️ | **Diagramas del modelo, notas y comentarios**: la IA lee las notas en cada pregunta; los comentarios son entre personas | [ADR 0009](docs/adr/0009-diagramas-notas-y-comentarios.md), [API](docs/API.md#diagramas-del-modelo) | nuevo en 1.2.0 |

*Estable* significa publicado en la [v1.0.0](https://github.com/jmmana/AskYourData/releases/tag/v1.0.0) y cubierto por pruebas en CI. *Experimental* significa beta o en construcción; espera cambios.

## Qué garantiza

El modelo no es una frontera de seguridad: los permisos, los filtros y los límites son código determinista que corre **después** de la IA. Esto se cumple para todo SQL, venga de donde venga, incluido el que arma el propio motor:

| | Regla |
|---|---|
| 1️⃣ | **Una sola sentencia** y que sea una consulta (`SELECT`, `UNION`, `WITH … SELECT`). Nada apilado tras un `;` |
| 2️⃣ | **Solo lectura en todo el árbol sintáctico**: ningún nodo de escritura a ninguna profundidad, así que un `DELETE` escondido en un CTE o un `SELECT … INTO` se rechazan |
| 3️⃣ | **Tablas y columnas en lista blanca**: solo lo que declara el modelo semántico; las columnas ocultas y las tablas ocultas del rol no se pueden referenciar, ni con `SELECT *` |
| 4️⃣ | **Funciones prohibidas** por dialecto (lectores de archivos, esperas, shells, llamadas de red) |
| 5️⃣ | **Filtro del rol** inyectado como tabla derivada, y un **límite de filas** y un **tiempo máximo** en cada consulta |
| 6️⃣ | **Lo que se ejecuta es lo que se validó**: el SQL se regenera desde el árbol verificado, en tu dialecto, y se ejecuta con un usuario de base de solo lectura |
| 🔒 | **Falla cerrado**: si el SQL no se puede analizar o falta un atributo del usuario que un filtro necesita, la respuesta es no |

El modelo de amenazas completo, los niveles de privacidad y **lo que AskYourData no garantiza** (por ejemplo, que la respuesta sea correcta: garantiza que es segura y verificable) están en [docs/SEGURIDAD.md](docs/SEGURIDAD.md). El guardián es [sqlguardllm](https://github.com/jmmana/sqlguardllm), una librería aparte; este repositorio la fija en `>=1.1,<2`.

## Cómo funciona

![Recorrido por AskYourData con la demo: pregunta, aclaración del período, razonamiento, respuesta, gráfico, SQL, diagrama, tablero y auditoría](docs/assets/demo.gif)

*Grabado en la app con la demo omnicanal y `gemma4:31b`: de la pregunta a la respuesta, el SQL, el diagrama, un tablero y la auditoría.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-flow-dark.png">
  <img alt="Flujo: pregunta, razonamiento, SQL seguro, resultado, respuesta." src="docs/assets/banner-flow-light.png" width="100%">
</picture>

```mermaid
flowchart LR
    U["El usuario hace<br/>una pregunta"] --> UN["Entender<br/>(la única llamada obligatoria a la IA)"]
    UN -->|"ambigua"| CL["Preguntar al usuario<br/>opciones de un clic"]
    CL -->|"respuesta"| UN
    UN -->|"métrica del catálogo"| VE["Verificar el plan<br/>métrica · dimensiones · período"]
    UN -->|"ninguna métrica aplica"| FR["SQL libre<br/>escrito por la IA"]
    VE -->|"falta el período"| CL
    VE --> BU["Construir el SQL<br/>desde tu catálogo, sin IA"]
    BU --> GU{"Guardián SQL<br/>sqlguardllm"}
    FR --> GU
    GU -->|"rechazado"| RP["Reparar con la IA<br/>solo SQL libre, intentos limitados"]
    RP --> GU
    GU -->|"rechazo definitivo"| ER["Error con el motivo"]
    GU -->|"SQL del catálogo"| EX[("Ejecutar en tu base<br/>usuario de solo lectura")]
    GU -->|"SQL libre"| CH{"Comprobar la cifra<br/>período · valores · agrupación"}
    CH -->|"no responde lo preguntado"| RP
    CH -->|"valor que la base no tiene"| CL
    CH --> EX
    EX --> AN["Responder<br/>contrastado con el resultado"]
    AN --> AU["Auditoría<br/>pregunta, SQL y lo enviado a la IA"]
    AN --> TA["Guardar la pregunta<br/>y verla en un tablero, sin IA"]
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.png">
  <img alt="Arquitectura: tu app o navegador habla con AskYourData (razonamiento, guardián de SQL, respuesta), que usa el proveedor de IA que elijas y una conexión de solo lectura a tu base de datos." src="docs/assets/architecture-light.png" width="100%">
</picture>

Cada paso llega al chat **en vivo** (Server-Sent Events): ves el razonamiento mientras ocurre, no un spinner. Los estados, el contrato del plan, cuándo pregunta y cómo se resuelven las fechas: [docs/FLUJO_CONVERSACIONAL.md](docs/FLUJO_CONVERSACIONAL.md). Componentes, modelo de datos y decisiones de diseño: [docs/ARQUITECTURA.md](docs/ARQUITECTURA.md).

## Modelo semántico en un archivo

El modelo semántico es lo que AskYourData sabe de tu base. Lo armas desde la interfaz (importando DDL, un diccionario, o leyendo la base conectada) o lo versionas como YAML junto a tu código. Este es un extracto del modelo de la demo ([`examples/ventas/semantic-model.yaml`](examples/ventas/semantic-model.yaml)):

```yaml
metrics:
  - name: ventas_netas
    label: Ventas netas
    synonyms: [ventas, cuánto vendí, facturación, ingresos]
    table: facturas
    expression: SUM(total)
    time_column: fecha
    filters: ["estado = 'PAGADA'"]
    requires_period: true          # si no dicen el período, se pregunta
    dimensions: [sucursales.nombre, facturas.canal, clientes.segmento]

summary_tables:
  - table: ventas_mensuales
    grain: month
    time_column: mes
    includes_current_period: false # se carga al cierre: no sirve para «este mes»
    metrics:
      ventas_netas: SUM(total_ventas)

security:
  roles:
    - name: gerente_sucursal
      filters:
        - table: facturas
          condition: sucursal_id IN ({user.sucursales})   # sale del usuario autenticado, nunca de la IA
```

Referencia de campos y reglas: [docs/MODELO_SEMANTICO.md](docs/MODELO_SEMANTICO.md).

## Proveedores de IA

| Tipo | Proveedores | Cómo se conecta |
|---|---|---|
| **API directa** | Anthropic (Claude) · OpenAI (ChatGPT) · Google Gemini · Mistral · xAI (Grok) · Groq | API key |
| **Plataformas cloud** | AWS Bedrock · Azure OpenAI / AI Foundry · Google Vertex AI · OpenRouter | Credenciales de la plataforma (IAM, endpoint + key, cuenta de servicio, token) |
| **Modelos chinos** | DeepSeek · Qwen · Kimi (Moonshot) · GLM (Zhipu / Z.ai) · MiniMax · Doubao | API key, con endpoint internacional o de China continental |
| **Local** | Ollama · vLLM · LM Studio · cualquier servidor compatible con OpenAI | URL del servidor; nada sale de tu red |

Se configuran desde una galería con formulario guiado y botón **Probar conexión**, o como código en [`askyourdata.example.yaml`](examples/askyourdata.example.yaml). Un modelo potente puede razonar y uno más económico redactar la respuesta, con respaldo automático. Campos por proveedor y reglas de privacidad: [docs/PROVEEDORES_IA.md](docs/PROVEEDORES_IA.md). La pasarela es [LiteLLM](https://github.com/BerriAI/litellm) ([ADR 0002](docs/adr/0002-litellm-como-pasarela-de-ia.md)).

## Bases de datos

| Motor | Dialecto | Driver | Probado contra un servidor real en CI |
|---|---|---|---|
| PostgreSQL / Amazon Redshift | `postgres` / `redshift` | psycopg | PostgreSQL 16 |
| Microsoft SQL Server / Azure SQL | `tsql` | pyodbc | SQL Server 2022 |
| MySQL / MariaDB | `mysql` | PyMySQL | MySQL 8 |
| Oracle | `oracle` | python-oracledb | no |
| Snowflake | `snowflake` | snowflake-sqlalchemy | no |
| Google BigQuery | `bigquery` | sqlalchemy-bigquery | no |
| SQLite (demo y pruebas) | `sqlite` | incluido | sí |

En los motores marcados «no», las reglas de dialecto (límites, literales de fecha, truncado) están cubiertas por pruebas unitarias, pero en CI no corre un servidor real. Diferencias de dialecto y cómo crear un usuario de solo lectura en cada motor: [docs/BASES_DE_DATOS.md](docs/BASES_DE_DATOS.md).

## Intégralo en tu app

AskYourData no tiene que ser otra pestaña: puede vivir dentro de tu producto.

| Modo | Quién llama | Credencial |
|---|---|---|
| **App completa** | Personas, desde la interfaz de AskYourData | Usuario y contraseña, o [Google, Microsoft u otro proveedor OpenID Connect](docs/DESPLIEGUE.md#entrar-con-google-o-microsoft) |
| **API sin interfaz** | Tu backend: pregunta y recibe SQL, resultado y respuesta | Una **API key de servidor** (`ayd_...`) con alcances, fuentes y roles |
| **Chat embebido** | Tu frontend, con tus colores y tus usuarios | Un **token de sesión** de 15 minutos que emite tu backend; la API key nunca llega al navegador |

Tu backend dice en nombre de qué usuario se pregunta (`id`, `role`, `attributes`) y AskYourData aplica los filtros de ese rol, dentro del techo que fija la API key. El flujo, ejemplos de backend y despliegue junto a tu app: [docs/INTEGRACION.md](docs/INTEGRACION.md).

**Widget embebido** (142,1 KB de un presupuesto de 150 KB comprimidos con gzip, que el CI comprueba con [`check-size.mjs`](embed/scripts/check-size.mjs)):

```html
<script src="https://askyourdata.tuempresa.com/embed/v1/askyourdata.js" defer></script>
<askyourdata-chat base-url="https://askyourdata.tuempresa.com" lang="es" theme="auto"></askyourdata-chat>
```

**SDKs oficiales**, los tres en beta y publicados juntos con la misma versión (las primeras betas, del 2026-12-10, fueron `0.1.0b1` en PyPI y `0.1.0-beta.1` en npm y NuGet). Cada ejemplo de abajo se ejecutó contra una instancia local con una API key real. `datasource` es el id de la fuente de datos. Cada README tiene más: instalación, errores, autenticación y compatibilidad (en inglés).

<table>
<tr><th>Python <a href="sdks/python/README.md">(guía)</a></th></tr>
<tr><td>

```bash
pip install --pre askyourdata "httpx<1"
```

```python
import os
from askyourdata import AskYourData, EndUser

client = AskYourData(base_url=os.environ["ASKYOURDATA_URL"], api_key=os.environ["ASKYOURDATA_API_KEY"])
user = EndUser(id="u-123", role="gerente_sucursal", attributes={"sucursales": [1, 2]})

for event in client.chat_stream("¿Cuánto vendí este mes?", datasource=os.environ["ASKYOURDATA_DATASOURCE"], user=user):
    if event.type == "answer.delta":
        print(event.data.text, end="")
    elif event.type == "sql":
        print("\nSQL:", event.data.sql)
```

</td></tr>
<tr><th>TypeScript, Node 18+ <a href="sdks/typescript/README.md">(guía)</a></th></tr>
<tr><td>

```bash
npm install @askyourdata/client
```

```ts
import { AskYourData } from "@askyourdata/client";

const client = new AskYourData({ baseUrl: process.env.ASKYOURDATA_URL!, apiKey: process.env.ASKYOURDATA_API_KEY!, datasource: process.env.ASKYOURDATA_DATASOURCE });
const user = { id: "u-123", role: "gerente_sucursal", attributes: { sucursales: [1, 2] } };

for await (const event of client.chatStream({ message: "¿Cuánto vendí este mes?", user })) {
  if (event.type === "answer.delta") process.stdout.write(event.data.text);
  if (event.type === "sql") console.log("\nSQL:", event.data.sql);
}
```

</td></tr>
<tr><th>.NET 8+ <a href="sdks/dotnet/README.md">(guía)</a></th></tr>
<tr><td>

```bash
dotnet add package AskYourData --prerelease
```

```csharp
using AskYourData;

using var client = new AskYourDataClient(baseUrl, apiKey, datasource: datasource);
var user = new EndUser("u-123", Role: "gerente_sucursal",
    Attributes: new Dictionary<string, object?> { ["sucursales"] = new[] { 1, 2 } });

await foreach (TurnEvent ev in client.ChatStreamAsync(new ChatRequest("¿Cuánto vendí este mes?", user)))
{
    if (ev is AnswerDeltaEvent d) Console.Write(d.Text);
    if (ev is SqlEvent sql) Console.WriteLine($"\nSQL: {sql.Data.Sql}");
}
```

</td></tr>
</table>

Por ahora el paquete de Python necesita `"httpx<1"`: el `--pre` de pip también acepta versiones de desarrollo de `httpx 1.0`, cuyo cliente cambió. Cómo se publican los SDKs: [docs/RELEASING-SDKS.md](docs/RELEASING-SDKS.md) (en inglés).

## Estado del proyecto

AskYourData está en **desarrollo activo**. La [v1.4.1](https://github.com/jmmana/AskYourData/releases/tag/v1.4.1) ya está publicada y el flujo principal funciona de punta a punta: inicio de sesión, carga de una demo a elección (Ventas o el comercio omnicanal de 26 tablas), proveedor de IA (incluido Ollama local), chat con respuesta en streaming, modelo semántico con roles, auditoría y métricas. Cada tarea es un issue con objetivo, criterios de aceptación verificables, archivos y tamaño.

| Hito | Qué entrega | Estado |
|---|---|---|
| [**M0 · Fundaciones**](https://github.com/jmmana/AskYourData/milestone/1) | Backend y frontend que compilan, CI, imagen única con SQLite, BD de la app, configuración validada, dataset demo | cerrado |
| [**M1 · MVP «¿Cuánto vendí?»**](https://github.com/jmmana/AskYourData/milestone/2) | Modelo semántico, motor de consultas, agente con aclaraciones, chat con razonamiento visible | cerrado (v0.1.0) |
| [**M2 · Cualquier IA**](https://github.com/jmmana/AskYourData/milestone/3) | Hub completo de proveedores, enrutamiento por tarea con respaldo | cerrado |
| [**M3 · Listo para empresa**](https://github.com/jmmana/AskYourData/milestone/4) | Login y roles, auditoría, niveles de privacidad, API keys, chat embebible, SDKs | cerrado |
| [**M4 · Calidad medible**](https://github.com/jmmana/AskYourData/milestone/5) | Set de evaluación, observabilidad, pruebas multimotor, v1.0 | cerrado (v1.0.0) |

**Lo que sigue:** la migración de la interfaz a WarUI ([#234](https://github.com/jmmana/AskYourData/issues/234)). El producto cambió de nombre a AskYourData el 2026-12-09; las notas de migración están en el [CHANGELOG](CHANGELOG.md). Plan detallado en [docs/ROADMAP.md](docs/ROADMAP.md) y avance en vivo en el [tablero del proyecto](https://github.com/users/jmmana/projects/2).

### Pruebas

Todas corren en el [CI](https://github.com/jmmana/AskYourData/actions/workflows/ci.yml) en cada cambio. Para correrlas en local:

| Suite | Desde | Comando |
|---|---|---|
| Backend | `backend/` | `uv run pytest` |
| Preguntas de referencia, con respuestas de la IA grabadas | `backend/` | `uv run python -m app.eval.recorded` |
| Interfaz | `frontend/` | `pnpm test` y, con navegador, `pnpm test:e2e` |
| Chat embebido | `embed/` | `pnpm test` |

Las pruebas contra PostgreSQL, MySQL y SQL Server reales se omiten en local si no hay servidores; el CI las corre siempre.

**Exactitud con una IA real.** Con `gemma4:31b`, el 2026-12-24 y en una corrida, la demo omnicanal acertó 102 de 102 preguntas y «Ventas», 142 de 143. La IA varía entre corridas. Cómo se mide: [evals/README.md](evals/README.md).

## Documentación

| Documento | Para qué |
|---|---|
| [Visión](docs/VISION.md) | Problema, usuarios, alcance y qué **no** es AskYourData |
| [Arquitectura](docs/ARQUITECTURA.md) | Componentes, secuencias, modelo de datos, estructura del repo |
| [Flujo conversacional](docs/FLUJO_CONVERSACIONAL.md) | Estados del agente, cuándo pregunta, cómo resuelve fechas, eventos SSE |
| [Modelo semántico](docs/MODELO_SEMANTICO.md) | Formatos de importación, métricas, tablas resumidas, roles |
| [Proveedores de IA](docs/PROVEEDORES_IA.md) | Catálogo, credenciales, enrutamiento, privacidad |
| [Bases de datos](docs/BASES_DE_DATOS.md) | Motores, dialectos, usuario de solo lectura |
| [Seguridad](docs/SEGURIDAD.md) | Modelo de amenazas y capas de defensa |
| [Interfaz](docs/INTERFAZ.md) | Pantallas, principios de diseño, accesibilidad |
| [Integración](docs/INTEGRACION.md) | API keys, chat embebido, SDKs y despliegue junto a tu app |
| [API](docs/API.md) | Endpoints REST `/api/v1` y eventos de streaming |
| [Observabilidad](docs/OBSERVABILIDAD.md) | Métricas, trazas y registros |
| [Publicar los SDKs](docs/RELEASING-SDKS.md) | Configuración de Trusted Publishing y cómo cortar una versión `sdk-v*` (en inglés) |
| [Decisiones (ADR)](docs/adr/README.md) | Por qué LiteLLM, sqlglot, SSE, tabla derivada para roles… |
| [Guía de la demo](docs/DEMO.md) | Cargar, regenerar y apagar las bases de ejemplo; el esquema omnicanal está en [DEMO_OMNICANAL.md](docs/DEMO_OMNICANAL.md) |
| [Roadmap](docs/ROADMAP.md) | Hitos, épicas y tareas |

## Contribuir

Las ideas, dudas y críticas son bienvenidas. Lee [CONTRIBUTING.md](CONTRIBUTING.md) para ver cómo se escriben los issues (objetivo, criterios verificables, archivos, tamaño) y cómo se trabaja una tarea. Las convenciones del repositorio para personas y agentes están en [AGENTS.md](AGENTS.md).

## Seguridad

Si encuentras una vulnerabilidad, **no abras un issue público**: repórtala en privado como se explica en [SECURITY.md](SECURITY.md). Una forma de saltarse el guardián SQL también es una vulnerabilidad de [sqlguardllm](https://github.com/jmmana/sqlguardllm/blob/main/SECURITY.md).

## Licencia

[Apache-2.0](LICENSE) © 2026 Juan Castillo

## Descargas

<div align="center">

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jmmana/AskYourData/badges/chart-dark-es.svg"><img alt="Descargas por día" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/chart-light-es.svg"></picture>

</div>

## Autor

<div align="center">

<a href="https://www.linkedin.com/in/jmmana/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jmmana/AskYourData/badges/author-dark-es.svg"><img alt="Hecho por Juan Manuel Castillo Pinto" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/author-light-es.svg"></picture></a>

<a href="https://www.linkedin.com/in/jmmana/"><img alt="LinkedIn" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/linkedin-es.svg" height="36"></a>
<a href="https://wa.me/573502732433?text=Hola%20Juan%2C%20vi%20AskYourData%20en%20GitHub"><img alt="WhatsApp" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/whatsapp-es.svg" height="36"></a>
<a href="https://t.me/WarlockJuan"><img alt="Telegram" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/telegram-es.svg" height="36"></a>
<a href="mailto:jmmana@gmail.com"><img alt="jmmana@gmail.com" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/email-es.svg" height="36"></a>
<a href="https://warlockcode.com"><img alt="warlockcode.com" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/website-es.svg" height="36"></a>

</div>
