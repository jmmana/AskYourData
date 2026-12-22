import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { mockApi } from "./mocks";

/** Axe recorre también el Shadow DOM abierto de los componentes de WarUI. */
async function expectAccessible(page: Page): Promise<void> {
  // Los botones cambian de color con una transición: a mitad de camino el contraste no es el real.
  await page.evaluate(() =>
    Promise.allSettled(
      document.getAnimations().flatMap((a) => (a instanceof CSSTransition ? [a.finished] : [])),
    ),
  );
  const { violations } = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"])
    .analyze();
  const serious = violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  expect(serious, JSON.stringify(serious, null, 2)).toEqual([]);
}

const VIEWS = [
  { button: "Barras", chart: "war-bar-chart", name: /^Gráfico de barras de ventas, costos/ },
  { button: "Apiladas", chart: "war-bar-chart", name: /^Gráfico de barras apiladas/ },
  { button: "Circular", chart: "war-pie-chart", name: /^Gráfico de torta de ventas/ },
  { button: "Línea", chart: "war-line-chart", name: /^Gráfico de líneas/ },
  { button: "Área", chart: "war-line-chart", name: /^Gráfico de área/ },
];

for (const scheme of ["light", "dark"] as const) {
  test(`gráficos y visor SQL de WarUI accesibles (tema ${scheme})`, async ({ page }) => {
    await page.emulateMedia({ colorScheme: scheme });
    await mockApi(page);
    await page.goto("/chat");
    const question = page.getByRole("textbox", { name: "Pregunta" });
    await expect(question).toBeEnabled();
    await question.fill("Ventas y costos por sucursal");
    await question.press("Enter");

    for (const { button, chart, name } of VIEWS) {
      await page.getByRole("button", { name: button, exact: true }).click();
      await expect(page.locator(chart).getByRole("group", { name })).toBeVisible();
      await expectAccessible(page);
    }

    await page.getByRole("button", { name: /SQL/ }).first().click();
    await expect(page.getByRole("dialog").locator("war-code-view")).toContainText("SELECT");
    await expectAccessible(page);
  });
}
