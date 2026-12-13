import { expect, test } from "@playwright/test";
import { mockApi } from "./mocks";

const DEMO = {
  id: "ventas",
  name: "Ventas",
  description: "Tienda pequeña.",
  tables: 7,
  approx_size_mb: 2,
  approx_seconds: 5,
  uses_internet: false,
  status: "available",
  datasource_id: null,
};

test("instalación vacía: se carga la demo y se llega al chat", async ({ page }) => {
  await mockApi(page);
  let loaded = false;
  // Las rutas registradas después tienen prioridad sobre las de `mockApi`.
  await page.route("**/api/v1/datasources", (route) =>
    route.fulfill({
      json: loaded ? [{ id: "ds1", name: "Ventas", dialect: "sqlite" }] : [],
    }),
  );
  await page.route("**/api/v1/demos", (route) => route.fulfill({ json: [DEMO] }));
  await page.route("**/api/v1/demos/ventas", async (route) => {
    loaded = true;
    await route.fulfill({ status: 201, json: { datasource_id: "ds1" } });
  });

  await page.goto("/chat");
  await expect(page.getByRole("heading", { name: "¿Cargar datos de ejemplo?" })).toBeVisible();
  await expect(page.getByText("No usa internet")).toBeVisible();
  await page.getByRole("button", { name: "Cargar «Ventas»" }).click();
  await expect(page.getByRole("textbox", { name: "Pregunta" })).toBeVisible();
});
