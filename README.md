<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
  <img alt="AskYourData" src="docs/assets/logo-light.svg" width="380">
</picture>

### Ask your database the way you would ask your best analyst.

AskYourData is an AI chat that **reasons about your question, asks for what is missing and writes safe SQL** on your own database, with the AI provider you choose. It is for teams that want answers without handing a model free access to their data, and for developers who want to embed that chat in their own product.

<!-- Header buttons, download cards and the last sections: drawn every hour by .github/workflows/showcase.yml, following https://github.com/jmmana/.github/blob/main/STANDARD.md -->
<a href="https://github.com/jmmana/AskYourData/tree/main/docs"><img alt="Docs" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/button-docs.svg" height="36"></a>
<a href="https://github.com/jmmana/AskYourData/releases/latest"><img alt="Releases" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/button-releases.svg" height="36"></a>

<a href="#downloads"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jmmana/AskYourData/badges/total-dark.svg"><img alt="Total downloads across PyPI, npm and NuGet" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/total-light.svg"></picture></a>

<a href="https://pepy.tech/projects/askyourdata"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jmmana/AskYourData/badges/pypi-dark.svg"><img alt="PyPI downloads" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/pypi-light.svg"></picture></a>
<a href="https://npm-stat.com/charts.html?package=@askyourdata/client&amp;from=2026-12-10"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jmmana/AskYourData/badges/npm-dark.svg"><img alt="npm downloads" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/npm-light.svg"></picture></a>
<a href="https://www.nuget.org/packages/AskYourData"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jmmana/AskYourData/badges/nuget-dark.svg"><img alt="NuGet downloads" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/nuget-light.svg"></picture></a>

[![CI](https://github.com/jmmana/AskYourData/actions/workflows/ci.yml/badge.svg)](https://github.com/jmmana/AskYourData/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-3B82F6)](LICENSE)
[![Release](https://img.shields.io/github/v/release/jmmana/AskYourData?color=8B5CF6)](https://github.com/jmmana/AskYourData/releases/latest)
[![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](docs/ARQUITECTURA.md)
[![Built on sqlguardllm](https://img.shields.io/badge/SQL%20safety-sqlguardllm-10B981)](https://github.com/jmmana/sqlguardllm)

**English** · [Español](README.es.md)

**[Docs](docs/README.md)** · **[Quick start](#try-it-in-60-seconds)** · **[Integrate in your app](#integrate-in-your-app)** · **[Security model](docs/SEGURIDAD.md)** · **[API](docs/API.md)** · **[Roadmap](docs/ROADMAP.md)**

<img src="docs/assets/hero.en.svg" alt="A conversation in AskYourData: the user asks how much was sold, AskYourData asks for the period, the user answers this month, and AskYourData shows the validated SQL and the total sales" width="100%">

</div>

> [!NOTE]
> **v1.4.1 is released; the SDKs are in beta.** The app is usable end to end ([Project status](#project-status)). The three client SDKs first shipped on 2026-12-10 as `0.1.0b1` / `0.1.0-beta.1`; the registries list the latest beta. There is no prebuilt Docker image: clone the repository and Compose builds it. The documentation in [`docs/`](docs/README.md) is written in Spanish.

## Why it exists

A manager asks *"how much did we sell?"* and the answer takes days, because it depends on someone who knows SQL and knows the database. *Text-to-SQL* tools promise to fix that, but they **guess**: if you do not say the period they invent one, if they confuse a column they give you a wrong number with total confidence, and they run whatever the model writes.

| Question | A plain text-to-SQL tool | AskYourData |
|---|---|---|
| *"How much did I sell?"* (no period) | Picks a period and answers | Asks *"Which period?"* with one-click options, and shows what it understood |
| *"This month"* | The model computes the dates | Deterministic code computes them, in your time zone and fiscal calendar |
| "Net sales" | Whatever the model decides it means | The metric you defined once in the catalog, always calculated the same way |
| The model writes `DELETE` inside a CTE | Runs it, or blocks it by luck | Rejected: the SQL is checked on the whole syntax tree |
| A branch manager asks for all branches | Sees all branches | The role filter is injected into the SQL, and the model never decides it |
| A model returns a distorted figure | You read it as true | The answer is checked against the result; otherwise a local template is used |

Three ideas drive the design ([ADR 0001](docs/adr/0001-la-ia-propone-el-motor-dispone.md)):

1. **Ask before guessing.** When the period is missing, the metric is ambiguous or there are two stores called "Bogotá", it asks. You always see the reasoning: which metric, which dates, which table.
2. **The AI proposes, the engine decides.** The model understands intent and returns a structured plan. Dates come from deterministic code. The SQL for your metrics is built by the engine from your catalog. And **all** SQL, wherever it comes from, goes through a guard that cannot be talked into anything.
3. **Your AI, your database, your rules.** Claude, ChatGPT, Gemini, DeepSeek, Qwen or a local model. You decide what the model sees, what each role sees and what is audited.

## Try it in 60 seconds

You need Docker. The image is built from this repository, so the first build takes a few minutes.

```bash
git clone https://github.com/jmmana/AskYourData && cd AskYourData
cp .env.example .env
echo "ASKYOURDATA_ADMIN_EMAIL=you@example.com" >> .env
echo "ASKYOURDATA_ADMIN_PASSWORD=a-long-password" >> .env
docker compose up --build -d --wait
curl -s http://localhost:8080/api/v1/health
```

```json
{"status":"ok","version":"1.4.1"}
```

Open <http://localhost:8080> and sign in with that email and password. On first use, as the administrator, you will see **"Load sample data?"**: pick **Ventas (demo)** (7 tables) or **Comercio omnicanal (demo)** (26 tables) and press load. It takes a few seconds, uses no internet (the fictional data is generated on your server) and creates the data source with its semantic model and roles. Prefer scripts or an unattended deploy? Run `POST /api/v1/demos/omnicanal` or set `ASKYOURDATA_DEMO=true|ventas|omnicanal` in `.env` (empty = no demo). To answer, it needs an AI provider: add one under **Providers** (Claude, ChatGPT, Gemini, Ollama...), then ask *"How much did I sell?"*; the agent asks for the period and you answer *"This month"*. The SDKs do not include the demo: it lives in the server image. More: [demo guide](docs/DEMO.md) (in Spanish).

No API key for a provider? Run [Ollama](https://ollama.com) on your machine (`ollama pull qwen2.5:7b`) and add it with the URL `http://host.docker.internal:11434`. Compose also has profiles for PostgreSQL, a bundled Ollama and observability; see the header of [`docker-compose.yml`](docker-compose.yml).

The same thing without the browser, as your backend would do it. This is the exact script that was run against a local instance, with `qwen2.5:7b` on Ollama as the provider (added in the UI, or with the two calls below):

```bash
export ASKYOURDATA_URL=http://localhost:8080
TOKEN=$(curl -s "$ASKYOURDATA_URL/api/v1/auth/login" -H 'content-type: application/json' \
  -d '{"email":"you@example.com","password":"a-long-password"}' | jq -r .access_token)
DS=$(curl -s "$ASKYOURDATA_URL/api/v1/datasources" -H "authorization: Bearer $TOKEN" | jq -r '.[0].id')

# Add the provider once (skip this if you did it in the UI) and route the three AI tasks to it.
PID=$(curl -s "$ASKYOURDATA_URL/api/v1/providers" -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d '{"name":"local","kind":"ollama","model":"qwen2.5:7b","config":{"api_base":"http://host.docker.internal:11434"},"secrets":{},"params":{},"tasks":["planner","sql","answer"]}' | jq -r .id)
curl -s -X PUT "$ASKYOURDATA_URL/api/v1/providers/routing" -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d "{\"tasks\":{\"planner\":\"$PID\",\"sql\":\"$PID\",\"answer\":\"$PID\"},\"fallback\":[]}" > /dev/null

# An API key is a server credential. It is printed once.
KEY=$(docker compose exec -T askyourdata docker-entrypoint.sh askyourdata keys create \
  --name quickstart --scopes chat --datasource "$DS" --roles gerencia_general | grep '^ayd_')

curl -s "$ASKYOURDATA_URL/api/v1/chat" -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d "{\"message\": \"How much did I sell this month?\", \"datasource_id\": \"$DS\", \"user\": {\"id\": \"u-1\", \"role\": \"gerencia_general\"}}" \
  | jq '{status, answer, sql: .sql.sql}'
```

```json
{
  "status": "answered",
  "answer": "En diciembre de 2026 (hasta el 10 de diciembre), vendiste $15,173,699,295 COP. (Período: Diciembre 2026 (al día 10).)",
  "sql": "SELECT STRFTIME('%Y-%m-01', ventas_diarias.fecha) AS periodo, SUM(ventas_diarias.total_ventas) AS valor FROM ventas_diarias WHERE ventas_diarias.fecha >= '2026-12-01' AND ventas_diarias.fecha < '2027-01-01' GROUP BY STRFTIME('%Y-%m-01', ventas_diarias.fecha) ORDER BY periodo ASC LIMIT 1000"
}
```

The demo data and the model's wording are Spanish, so the answer is too. The exact text and the dates change with the model and the day.

## What you get

| | Capability | Where it lives | Status |
|---|---|---|---|
| 🧠 | **Visible reasoning and clarifying questions**: the agent shows what it understood and asks when something is missing | [`backend/app/agent`](backend/app/agent), [flow](docs/FLUJO_CONVERSACIONAL.md) | stable |
| 🛡️ | **Safe SQL** with [sqlguardllm](https://github.com/jmmana/sqlguardllm): one read-only statement, allowlisted tables and columns, denied functions, row limit | [`backend/app/engine/guard.py`](backend/app/engine/guard.py), [security](docs/SEGURIDAD.md) | stable |
| 🔑 | **Roles and row filters** injected as derived tables, with attributes of the signed-in user | [`backend/app/engine/rls.py`](backend/app/engine/rls.py), [ADR 0004](docs/adr/0004-filtro-por-rol-como-tabla-derivada.md) | stable |
| 🗂️ | **Semantic model studio**: import DDL, an Excel/CSV dictionary or the live schema; describe your business; AI suggestions you approve | [`backend/app/semantic`](backend/app/semantic), [semantic model](docs/MODELO_SEMANTICO.md) | stable |
| 📌 | **Saved questions and dashboards**: repeat a question, or see up to 12 together, on today's data without using AI; dashboards can be shared, and each person sees only what their role allows | [API](docs/API.md#preguntas-guardadas), [`frontend/src/features/dashboards`](frontend/src/features/dashboards) | new in 1.1.0 |
| 📐 | **Metric catalog and summary tables**: define "net sales" once; the engine uses a summary table when it answers equally well | [`backend/app/engine/catalog.py`](backend/app/engine/catalog.py), [`summary.py`](backend/app/engine/summary.py) | stable |
| 📅 | **Dates that do not fail**: "this month", "last quarter", "March 2025", "Q1", in Spanish and English, with your time zone and fiscal year | [`backend/app/engine/periods.py`](backend/app/engine/periods.py) | stable |
| 🔌 | **AI provider hub** with per-task routing and automatic fallback | [`backend/app/llm`](backend/app/llm), [providers](docs/PROVEEDORES_IA.md) | stable |
| 🔒 | **Privacy levels** toward the model (`schema`, `aggregates`, `samples`), encrypted credentials, an audit record per turn | [`backend/app/security`](backend/app/security), [`backend/app/audit`](backend/app/audit) | stable |
| 🧪 | **Measured accuracy**: a golden question set compares providers on accuracy, cost and latency | [`evals/`](evals/README.md), [`backend/app/eval`](backend/app/eval) | stable |
| 📊 | **Metrics and traces**: Prometheus metrics and OpenTelemetry | [observability](docs/OBSERVABILIDAD.md), [`observability/`](observability) | stable |
| 🌐 | **REST API** `/api/v1` with a published OpenAPI contract and breaking-change control in CI | [API](docs/API.md), [`docs/openapi/v1.json`](docs/openapi/v1.json) | stable |
| 🧩 | **Embeddable chat** `<askyourdata-chat>` and React package, with short-lived session tokens | [`embed/`](embed), [integration](docs/INTEGRACION.md) | stable |
| 📦 | **One container** with SQLite, plus Compose profiles and a Helm chart (tested on `kind`) | [`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml), [`deploy/helm`](deploy/helm) | stable |
| 📝 | **Rich answers**: a written analysis with facts checked against the data (off by default, `datasource.analysis`), a downloadable table (CSV, XLSX) and a SQL viewer | [ADR 0010](docs/adr/0010-analisis-del-resultado.md), [`backend/app/agent/analysis.py`](backend/app/agent/analysis.py) | experimental (analysis switch off by default) |
| 👁️ | **Who can see the SQL** is decided per role and enforced in the backend | [ADR 0012](docs/adr/0012-quien-puede-ver-el-sql.md) | stable |
| 🧰 | **Client SDKs** for Python, TypeScript and .NET: chat, typed SSE streaming, embed session tokens | [`sdks/`](sdks/README.md) | experimental (beta) |
| 🗺️ | **Model diagrams, notes and comments**: the AI reads the notes on every question; comments are between people | [ADR 0009](docs/adr/0009-diagramas-notas-y-comentarios.md), [API](docs/API.md#diagramas-del-modelo) | new in 1.2.0 |

*Stable* means shipped in [v1.0.0](https://github.com/jmmana/AskYourData/releases/tag/v1.0.0) and covered by tests in CI. *Experimental* means beta or still being built; expect changes.

## What it guarantees

The model is not a security boundary: permissions, filters and limits are deterministic code that runs **after** the AI. This is what holds for every SQL statement, wherever it comes from, including the ones the engine builds itself:

| | Rule |
|---|---|
| 1️⃣ | **One statement** that is a query (`SELECT`, `UNION`, `WITH ... SELECT`). Nothing stacked after a `;` |
| 2️⃣ | **Read-only across the whole syntax tree**: no write node at any depth, so a `DELETE` hidden in a CTE or a `SELECT ... INTO` is rejected |
| 3️⃣ | **Allowlisted tables and columns**: only what the semantic model declares; hidden columns and the role's hidden tables cannot be referenced, not even with `SELECT *` |
| 4️⃣ | **Denied functions** per dialect (file readers, sleeps, shells, network calls) |
| 5️⃣ | **Role filter** injected as a derived table, and a **row limit** and a **timeout** on every query |
| 6️⃣ | **What runs is what was validated**: the SQL is regenerated from the checked tree, in your dialect, and executed with a read-only database user |
| 🔒 | **Fails closed**: if the SQL cannot be parsed or a user attribute a filter needs is missing, the answer is no |

The full threat model, the privacy levels and **what AskYourData does not guarantee** (for example, that an answer is right: it guarantees that it is safe and verifiable) are in [docs/SEGURIDAD.md](docs/SEGURIDAD.md). The guard is [sqlguardllm](https://github.com/jmmana/sqlguardllm), a separate library; this repository pins `>=1.1,<2`.

## How it works

![A tour of AskYourData on the demo, in the Spanish interface: question, period clarification, reasoning, answer, chart, SQL, diagram, dashboard and audit log](docs/assets/demo.en.gif)

*Recorded in the app, in its Spanish interface, with the omnichannel demo and `gemma4:31b`: from the question to the answer, the SQL, the diagram, a dashboard and the audit log.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-flow-dark.png">
  <img alt="Flow: question, reasoning, safe SQL, result, answer." src="docs/assets/banner-flow-light.png" width="100%">
</picture>

```mermaid
flowchart LR
    U["User asks<br/>a question"] --> UN["Understand<br/>(the only required AI call)"]
    UN -->|"ambiguous"| CL["Ask the user<br/>one-click options"]
    CL -->|"answer"| UN
    UN -->|"catalog metric"| VE["Verify the plan<br/>metric · dimensions · period"]
    UN -->|"no metric applies"| FR["Free SQL<br/>written by the AI"]
    VE -->|"missing period"| CL
    VE --> BU["Build the SQL<br/>from your catalog, no AI"]
    BU --> GU{"SQL guard<br/>sqlguardllm"}
    FR --> GU
    GU -->|"rejected"| RP["Repair with the AI<br/>free SQL only, limited attempts"]
    RP --> GU
    GU -->|"rejected for good"| ER["Error with the reason"]
    GU -->|"catalog SQL"| EX[("Run on your database<br/>read-only user")]
    GU -->|"free SQL"| CH{"Check the figure<br/>period · values · grouping"}
    CH -->|"does not answer the question"| RP
    CH -->|"value not in the database"| CL
    CH --> EX
    EX --> AN["Answer<br/>checked against the result"]
    AN --> AU["Audit log<br/>question, SQL and what the AI received"]
    AN --> TA["Save the question<br/>and see it on a dashboard, no AI"]
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.png">
  <img alt="Architecture: your app or browser talks to AskYourData (reasoning, SQL guard, answer), which uses the AI provider you choose and a read-only connection to your database." src="docs/assets/architecture-light.png" width="100%">
</picture>

Every step reaches the chat **live** (Server-Sent Events): you watch the reasoning as it happens, not a spinner. States, the plan contract, when it asks and how dates are resolved: [docs/FLUJO_CONVERSACIONAL.md](docs/FLUJO_CONVERSACIONAL.md). Components, data model and design decisions: [docs/ARQUITECTURA.md](docs/ARQUITECTURA.md).

## Semantic model in one file

The semantic model is what AskYourData knows about your database. You build it in the interface (import DDL, a dictionary, or read the connected database) or keep it as YAML next to your code. This is an excerpt of the demo model ([`examples/ventas/semantic-model.yaml`](examples/ventas/semantic-model.yaml)); the names are Spanish because the demo data is:

```yaml
metrics:
  - name: ventas_netas
    label: Ventas netas
    synonyms: [ventas, cuánto vendí, facturación, ingresos]
    table: facturas
    expression: SUM(total)
    time_column: fecha
    filters: ["estado = 'PAGADA'"]
    requires_period: true          # if the period is not given, it asks
    dimensions: [sucursales.nombre, facturas.canal, clientes.segmento]

summary_tables:
  - table: ventas_mensuales
    grain: month
    time_column: mes
    includes_current_period: false # loaded at close: not usable for "this month"
    metrics:
      ventas_netas: SUM(total_ventas)

security:
  roles:
    - name: gerente_sucursal
      filters:
        - table: facturas
          condition: sucursal_id IN ({user.sucursales})   # from the signed-in user, never from the AI
```

Field reference and rules: [docs/MODELO_SEMANTICO.md](docs/MODELO_SEMANTICO.md).

## AI providers

| Type | Providers | How it connects |
|---|---|---|
| **Direct API** | Anthropic (Claude) · OpenAI (ChatGPT) · Google Gemini · Mistral · xAI (Grok) · Groq | API key |
| **Cloud platforms** | AWS Bedrock · Azure OpenAI / AI Foundry · Google Vertex AI · OpenRouter | Platform credentials (IAM, endpoint + key, service account, token) |
| **Chinese models** | DeepSeek · Qwen · Kimi (Moonshot) · GLM (Zhipu / Z.ai) · MiniMax · Doubao | API key, international or mainland endpoint |
| **Local** | Ollama · vLLM · LM Studio · any OpenAI-compatible server | Server URL; nothing leaves your network |

They are configured from a gallery with a guided form and a **Test connection** button, or as code in [`askyourdata.example.yaml`](examples/askyourdata.example.yaml). A strong model can reason and a cheaper one can write the answer, with automatic fallback. Fields per provider and the privacy rules: [docs/PROVEEDORES_IA.md](docs/PROVEEDORES_IA.md). The gateway is [LiteLLM](https://github.com/BerriAI/litellm) ([ADR 0002](docs/adr/0002-litellm-como-pasarela-de-ia.md)).

## Databases

| Engine | Dialect | Driver | Run against a real server in CI |
|---|---|---|---|
| PostgreSQL / Amazon Redshift | `postgres` / `redshift` | psycopg | PostgreSQL 16 |
| Microsoft SQL Server / Azure SQL | `tsql` | pyodbc | SQL Server 2022 |
| MySQL / MariaDB | `mysql` | PyMySQL | MySQL 8 |
| Oracle | `oracle` | python-oracledb | no |
| Snowflake | `snowflake` | snowflake-sqlalchemy | no |
| Google BigQuery | `bigquery` | sqlalchemy-bigquery | no |
| SQLite (demo and tests) | `sqlite` | included | yes |

The engines marked "no" have their dialect rules (limits, date literals, truncation) covered by unit tests, but no live server runs in CI. Dialect differences and how to create a read-only user in each engine: [docs/BASES_DE_DATOS.md](docs/BASES_DE_DATOS.md).

## Integrate in your app

AskYourData does not have to be another tab: it can live inside your product.

| Mode | Who calls | Credential |
|---|---|---|
| **Full app** | People, from the AskYourData interface | User and password, or [Google, Microsoft or another OpenID Connect provider](docs/DESPLIEGUE.md#entrar-con-google-o-microsoft) |
| **Headless API** | Your backend: asks and receives SQL, result and answer | A **server API key** (`ayd_...`) with scopes, data sources and roles |
| **Embedded chat** | Your frontend, with your colors and your users | A 15-minute **session token** that your backend issues; the API key never reaches the browser |

Your backend says on behalf of which user the question is asked (`id`, `role`, `attributes`) and AskYourData applies that role's filters, inside the ceiling set by the API key. The flow, backend examples and deployment next to your app: [docs/INTEGRACION.md](docs/INTEGRACION.md).

**Embedded widget** (142.1 KB of a 150 KB gzip budget, checked in CI by [`check-size.mjs`](embed/scripts/check-size.mjs)):

```html
<script src="https://askyourdata.yourcompany.com/embed/v1/askyourdata.js" defer></script>
<askyourdata-chat base-url="https://askyourdata.yourcompany.com" lang="en" theme="auto"></askyourdata-chat>
```

**Official SDKs**, all three in beta and released together with the same version (the first betas, on 2026-12-10, were `0.1.0b1` on PyPI and `0.1.0-beta.1` on npm and NuGet). Each example below was run against a local instance with a real API key. `datasource` is the id of the data source. Each README has more: install, errors, authentication and compatibility.

<table>
<tr><th>Python <a href="sdks/python/README.md">(docs)</a></th></tr>
<tr><td>

```bash
pip install --pre askyourdata "httpx<1"
```

```python
import os
from askyourdata import AskYourData, EndUser

client = AskYourData(base_url=os.environ["ASKYOURDATA_URL"], api_key=os.environ["ASKYOURDATA_API_KEY"])
user = EndUser(id="u-123", role="gerente_sucursal", attributes={"sucursales": [1, 2]})

for event in client.chat_stream("How much did I sell this month?", datasource=os.environ["ASKYOURDATA_DATASOURCE"], user=user):
    if event.type == "answer.delta":
        print(event.data.text, end="")
    elif event.type == "sql":
        print("\nSQL:", event.data.sql)
```

</td></tr>
<tr><th>TypeScript, Node 18+ <a href="sdks/typescript/README.md">(docs)</a></th></tr>
<tr><td>

```bash
npm install @askyourdata/client
```

```ts
import { AskYourData } from "@askyourdata/client";

const client = new AskYourData({ baseUrl: process.env.ASKYOURDATA_URL!, apiKey: process.env.ASKYOURDATA_API_KEY!, datasource: process.env.ASKYOURDATA_DATASOURCE });
const user = { id: "u-123", role: "gerente_sucursal", attributes: { sucursales: [1, 2] } };

for await (const event of client.chatStream({ message: "How much did I sell this month?", user })) {
  if (event.type === "answer.delta") process.stdout.write(event.data.text);
  if (event.type === "sql") console.log("\nSQL:", event.data.sql);
}
```

</td></tr>
<tr><th>.NET 8+ <a href="sdks/dotnet/README.md">(docs)</a></th></tr>
<tr><td>

```bash
dotnet add package AskYourData --prerelease
```

```csharp
using AskYourData;

using var client = new AskYourDataClient(baseUrl, apiKey, datasource: datasource);
var user = new EndUser("u-123", Role: "gerente_sucursal",
    Attributes: new Dictionary<string, object?> { ["sucursales"] = new[] { 1, 2 } });

await foreach (TurnEvent ev in client.ChatStreamAsync(new ChatRequest("How much did I sell this month?", user)))
{
    if (ev is AnswerDeltaEvent d) Console.Write(d.Text);
    if (ev is SqlEvent sql) Console.WriteLine($"\nSQL: {sql.Data.Sql}");
}
```

</td></tr>
</table>

The Python package needs `"httpx<1"` for now: pip's `--pre` also accepts `httpx 1.0` development builds, whose client changed. Releasing the SDKs: [docs/RELEASING-SDKS.md](docs/RELEASING-SDKS.md).

## Project status

AskYourData is in **active development**. [v1.4.1](https://github.com/jmmana/AskYourData/releases/tag/v1.4.1) is released, and the main flow works end to end: sign in, load a sample dataset of your choice (Ventas or the 26-table omnichannel one), connect an AI provider (local Ollama included), chat with a streamed answer, a semantic model with roles, audit and metrics. Each task is an issue with a goal, verifiable acceptance criteria, files and size.

| Milestone | Delivers | State |
|---|---|---|
| [**M0 · Foundations**](https://github.com/jmmana/AskYourData/milestone/1) | Backend and frontend that build, CI, single image with SQLite, app database, validated config, demo dataset | closed |
| [**M1 · MVP "How much did I sell?"**](https://github.com/jmmana/AskYourData/milestone/2) | Semantic model, query engine, agent with clarifications, chat with visible reasoning | closed (v0.1.0) |
| [**M2 · Any AI**](https://github.com/jmmana/AskYourData/milestone/3) | Full provider hub, per-task routing with fallback | closed |
| [**M3 · Enterprise ready**](https://github.com/jmmana/AskYourData/milestone/4) | Login and roles, audit, privacy levels, API keys, embeddable chat, SDKs | closed |
| [**M4 · Measurable quality**](https://github.com/jmmana/AskYourData/milestone/5) | Evaluation set, observability, multi-engine tests, v1.0 | closed (v1.0.0) |

**What is next:** the interface migration to WarUI ([#234](https://github.com/jmmana/AskYourData/issues/234)). The product was renamed to AskYourData on 2026-12-09; the migration notes are in the [CHANGELOG](CHANGELOG.md). Detailed plan: [docs/ROADMAP.md](docs/ROADMAP.md) and the [project board](https://github.com/users/jmmana/projects/2).

### Tests

All of them run in [CI](https://github.com/jmmana/AskYourData/actions/workflows/ci.yml) on every change. To run them locally:

| Suite | From | Command |
|---|---|---|
| Backend | `backend/` | `uv run pytest` |
| Golden questions, with recorded AI answers | `backend/` | `uv run python -m app.eval.recorded` |
| Interface | `frontend/` | `pnpm test` and, with a browser, `pnpm test:e2e` |
| Embedded chat | `embed/` | `pnpm test` |

The tests against real PostgreSQL, MySQL and SQL Server are skipped locally when there are no servers; CI always runs them.

**Accuracy with a real AI.** With `gemma4:31b`, on 2026-12-24 and in one run, the omnichannel demo got 102 of 102 questions right and "Ventas" got 142 of 143. The AI varies between runs. How it is measured: [evals/README.md](evals/README.md).

## Documentation

The documents in [`docs/`](docs/README.md) are in Spanish.

| Document | What it is for |
|---|---|
| [Vision](docs/VISION.md) | The problem, the users, the scope and what AskYourData is **not** |
| [Architecture](docs/ARQUITECTURA.md) | Components, sequences, data model, repository layout |
| [Conversation flow](docs/FLUJO_CONVERSACIONAL.md) | Agent states, when it asks, how dates are resolved, SSE events |
| [Semantic model](docs/MODELO_SEMANTICO.md) | Import formats, metrics, summary tables, roles |
| [AI providers](docs/PROVEEDORES_IA.md) | Catalog, credentials, routing, privacy |
| [Databases](docs/BASES_DE_DATOS.md) | Engines, dialects, read-only user |
| [Security](docs/SEGURIDAD.md) | Threat model and layers of defense |
| [Interface](docs/INTERFAZ.md) | Screens, design principles, accessibility |
| [Integration](docs/INTEGRACION.md) | API keys, embedded chat, SDKs and deployment next to your app |
| [API](docs/API.md) | REST endpoints `/api/v1` and streaming events |
| [Observability](docs/OBSERVABILIDAD.md) | Metrics, traces and logs |
| [Releasing the SDKs](docs/RELEASING-SDKS.md) | Trusted Publishing setup and how to cut an `sdk-v*` release |
| [Decisions (ADR)](docs/adr/README.md) | Why LiteLLM, sqlglot, SSE, a derived table for roles... |
| [Demo guide](docs/DEMO.md) | Loading, regenerating and turning off the sample datasets; the omnichannel schema is in [DEMO_OMNICANAL.md](docs/DEMO_OMNICANAL.md) |
| [Roadmap](docs/ROADMAP.md) | Milestones, epics and tasks |

## Contributing

Ideas, questions and criticism are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) to see how issues are written (goal, verifiable criteria, files, size) and how a task is worked. The repository conventions for people and agents are in [AGENTS.md](AGENTS.md).

## Security

If you find a vulnerability, **do not open a public issue**: report it privately as described in [SECURITY.md](SECURITY.md). A way past the SQL guard is a vulnerability in [sqlguardllm](https://github.com/jmmana/sqlguardllm/blob/main/SECURITY.md) too.

## License

[Apache-2.0](LICENSE) © 2026 Juan Castillo

## Downloads

<div align="center">

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jmmana/AskYourData/badges/chart-dark.svg"><img alt="Downloads per day" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/chart-light.svg"></picture>

</div>

## Built by

<div align="center">

<a href="https://www.linkedin.com/in/jmmana/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jmmana/AskYourData/badges/author-dark.svg"><img alt="Built by Juan Manuel Castillo Pinto" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/author-light.svg"></picture></a>

<a href="https://www.linkedin.com/in/jmmana/"><img alt="LinkedIn" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/linkedin.svg" height="36"></a>
<a href="https://wa.me/573502732433?text=Hi%20Juan%2C%20I%20found%20AskYourData%20on%20GitHub"><img alt="WhatsApp" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/whatsapp.svg" height="36"></a>
<a href="https://t.me/WarlockJuan"><img alt="Telegram" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/telegram.svg" height="36"></a>
<a href="mailto:jmmana@gmail.com"><img alt="jmmana@gmail.com" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/email.svg" height="36"></a>
<a href="https://warlockcode.com"><img alt="warlockcode.com" src="https://raw.githubusercontent.com/jmmana/AskYourData/badges/website.svg" height="36"></a>

</div>
