import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import { mockApi } from "./mocks";

const VENTAS = { id: "ds1", name: "Ventas", dialect: "sqlite" };
const ERP = {
  id: "ds2",
  name: "erp",
  dialect: "postgres",
  url: "postgresql://***:***@db:5432/erp",
  execute: false,
  max_rows: 1000,
  timeout_seconds: 30,
  privacy: "schema",
  managed_by: "ui",
  last_test_ok: null,
  last_test_at: null,
  last_test_error_kind: null,
};

test("conectar la base con solo la URL y preguntar en el chat", async ({ page }) => {
  await mockApi(page);
  let created = false;
  let sent: Record<string, unknown> | null = null;
  // Las rutas registradas después tienen prioridad sobre las de `mockApi`.
  await page.route("**/api/v1/datasources", async (route) => {
    if (route.request().method() === "POST") {
      sent = route.request().postDataJSON() as Record<string, unknown>;
      created = true;
      return route.fulfill({ status: 201, json: { ...ERP, model_ready: true, model_error: null } });
    }
    return route.fulfill({ json: created ? [ERP, VENTAS] : [VENTAS] });
  });
  let asked: Record<string, unknown> | null = null;
  page.on("request", (request) => {
    if (request.url().endsWith("/api/v1/chat/stream")) {
      asked = request.postDataJSON() as Record<string, unknown>;
    }
  });

  await page.goto("/fuentes-de-datos");
  await page.getByRole("button", { name: "Nueva fuente" }).click();
  await page.getByLabel("URL de conexión").fill("postgresql://lector:clave@db:5432/erp");
  await expect(page.getByText("Motor detectado: PostgreSQL.")).toBeVisible();
  await page.getByRole("button", { name: "Conectar" }).click();

  await expect(page).toHaveURL(/\/chat\?fuente=ds2$/);
  expect(sent).toEqual({
    url: "postgresql://lector:clave@db:5432/erp",
    execute: false,
    max_rows: 1000,
    timeout_seconds: 30,
    privacy: "schema",
  });
  await expect(page.getByRole("combobox", { name: "Fuente de datos" })).toHaveValue("ds2");
  const question = page.getByRole("textbox", { name: "Pregunta" });
  await question.fill("¿Cuántos clientes hay?");
  await question.press("Enter");
  await expect(page.getByText("¿De qué periodo?")).toBeVisible();
  expect(asked).toMatchObject({ datasource_id: "ds2", message: "¿Cuántos clientes hay?" });
});

test("si la base no responde, lo dice y Reintentar lleva al chat", async ({ page }) => {
  await mockApi(page);
  let created = false;
  let retries = 0;
  await page.route("**/api/v1/datasources", async (route) => {
    if (route.request().method() === "POST") {
      created = true;
      return route.fulfill({
        status: 201,
        json: {
          ...ERP,
          model_ready: false,
          model_error: "No se pudo leer el esquema de la base: no se pudo alcanzar la base de datos",
        },
      });
    }
    return route.fulfill({ json: created ? [ERP, VENTAS] : [VENTAS] });
  });
  await page.route("**/api/v1/datasources/ds2/semantic/auto", async (route) => {
    retries += 1;
    return route.fulfill({ json: { version: 1, created_by: null, auto_generated: true } });
  });

  await page.goto("/fuentes-de-datos");
  await page.getByRole("button", { name: "Nueva fuente" }).click();
  await page.getByLabel("URL de conexión").fill("postgresql://lector:clave@db:5432/erp");
  await page.getByRole("button", { name: "Conectar" }).click();

  const dialog = page.getByRole("dialog");
  await expect(dialog.getByRole("alert")).toHaveText(
    "No se pudo leer el esquema de la base: no se pudo alcanzar la base de datos",
  );
  await dialog.getByRole("button", { name: "Reintentar" }).click();
  await expect(page).toHaveURL(/\/chat\?fuente=ds2$/);
  expect(retries).toBe(1);
});

for (const scheme of ["light", "dark"] as const) {
  test(`el formulario de una sola URL no tiene violaciones serias (tema ${scheme})`, async ({
    page,
  }) => {
    await page.emulateMedia({ colorScheme: scheme });
    await mockApi(page);
    await page.route("**/api/v1/datasources", (route) => route.fulfill({ json: [ERP] }));
    await page.goto("/fuentes-de-datos");
    await page.getByRole("button", { name: "Nueva fuente" }).click();
    await page.getByLabel("URL de conexión").fill("mysql://lector:clave@db/erp");
    await expect(page.getByText("Motor detectado: MySQL / MariaDB.")).toBeVisible();
    await page.getByText("Opciones avanzadas").click();

    const { violations } = await new AxeBuilder({ page })
      .include("[role=dialog]")
      .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"])
      .analyze();
    const serious = violations.filter((v) => v.impact === "serious" || v.impact === "critical");
    expect(serious, JSON.stringify(serious, null, 2)).toEqual([]);
  });
}
