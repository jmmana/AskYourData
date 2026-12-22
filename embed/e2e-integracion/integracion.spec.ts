import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import type { Page } from "@playwright/test";
import { ASKYOURDATA, FOLDER, HOST } from "./entorno.mjs";

// Ver playwright.config.ts: Node no ve las exportaciones con nombre de @playwright/test como ESM.
const { expect, test } = createRequire(import.meta.url)(
  "@playwright/test",
) as typeof import("@playwright/test");

const read = (name: string) => readFileSync(join(FOLDER, name), "utf8").trim();

interface Exchange {
  url: string;
  sent: string;
  received: string;
}

/** Guarda todo lo que sale del navegador y todo lo que recibe: URL, cabeceras y cuerpos. */
function recordTraffic(page: Page): () => Promise<Exchange[]> {
  const pending: Promise<Exchange>[] = [];
  page.on("requestfinished", (request) => {
    pending.push(
      (async () => {
        const response = await request.response();
        // Una redirección no tiene cuerpo.
        const body = await response?.text().catch(() => "");
        return {
          url: request.url(),
          sent: JSON.stringify([request.url(), await request.allHeaders(), request.postData()]),
          received: JSON.stringify([await response?.allHeaders(), body]),
        };
      })(),
    );
  });
  return () => Promise.all(pending);
}

async function askAs(page: Page, username: string): Promise<void> {
  await page.goto(HOST);
  await page.getByLabel("Usuario").fill(username);
  await page.getByLabel("Contraseña").fill(`clave-${username}-1234`);
  await page.getByRole("button", { name: "Entrar" }).click();
  const chat = page.locator("askyourdata-chat");
  await chat.locator("textarea").fill("ventas por sucursal");
  await chat.locator("textarea").press("Enter");
  await expect(chat.getByText("Listo.")).toBeVisible();
}

for (const { username, branch, other } of [
  { username: "ana", branch: 1, other: 2 },
  { username: "bruno", branch: 2, other: 1 },
]) {
  test(`${username} entra en la app anfitriona, ve solo su sucursal y nunca recibe la API key`, async ({
    page,
    context,
  }) => {
    const traffic = recordTraffic(page);
    await askAs(page, username);

    const names = JSON.parse(read("sucursales.json")) as Record<string, string>;
    const exchanges = await traffic();
    const stream = exchanges.find((e) => e.url === `${ASKYOURDATA}/api/v1/chat/stream`);
    expect(stream, "el navegador habla con AskYourData").toBeDefined();
    expect(stream?.received).toContain(names[branch]);
    for (const [id, name] of Object.entries(names)) {
      if (Number(id) !== branch) expect(stream?.received).not.toContain(name);
    }
    await expect(page.locator("askyourdata-chat").getByText(names[branch]).first()).toBeVisible();
    await expect(page.locator("askyourdata-chat").getByText(names[other])).toHaveCount(0);

    // La key es `ayd_<id>_<secreto>`: no debe aparecer entera ni su parte secreta.
    const key = read("api_key");
    const secret = /^ayd_[^_]+_(.+)$/.exec(key)?.[1] ?? "";
    expect(secret.length).toBeGreaterThan(20);
    expect(exchanges.some((e) => e.url === `${HOST}/askyourdata-token`)).toBe(true);
    const seen = JSON.stringify([
      exchanges,
      await context.storageState(),
      await page.content(),
    ]);
    // Con `includes`, un fallo no imprime la key en el registro.
    expect(seen.includes(key), "la API key llegó al navegador").toBe(false);
    expect(seen.includes(secret), "el secreto de la API key llegó al navegador").toBe(false);
  });
}
