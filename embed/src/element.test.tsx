import { act, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { defineAskYourDataChat } from "./element";
import type { AskYourDataChatElement } from "./element";

function jwt(claims: Record<string, unknown>): string {
  return `cabecera.${btoa(JSON.stringify(claims))}.firma`;
}

const encoder = new TextEncoder();

function sse(events: [string, unknown][]): Response {
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const [type, data] of events) {
        controller.enqueue(encoder.encode(`event: ${type}\ndata: ${JSON.stringify(data)}\n\n`));
      }
      controller.close();
    },
  });
  return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
}

const answer = (text: string): Response =>
  sse([
    ["turn.started", { turn_id: "t1", conversation_id: "c1" }],
    ["answer", { text }],
    ["turn.completed", { usage: { tokens_in: 1, tokens_out: 1, cost_usd: 0 }, elapsed_ms: 5 }],
  ]);

function mount(attributes: Record<string, string> = {}): AskYourDataChatElement {
  const element = document.createElement("askyourdata-chat") as AskYourDataChatElement;
  element.setAttribute("base-url", "https://askyourdata.example.com");
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  act(() => {
    document.body.append(element);
  });
  return element;
}

const shadow = (element: AskYourDataChatElement) => element.shadowRoot as ShadowRoot;

beforeAll(() => defineAskYourDataChat());
afterEach(() => {
  document.body.replaceChildren();
  vi.unstubAllGlobals();
});

describe("<askyourdata-chat>", () => {
  it("se pinta dentro del Shadow DOM y no deja nada en la página", () => {
    const element = mount();
    expect(shadow(element).querySelector("textarea")).not.toBeNull();
    expect(shadow(element).querySelector("style")).not.toBeNull();
    expect(document.body.querySelector("textarea")).toBeNull();
    expect(document.head.querySelector("style")).toBeNull();
  });

  it("usa lang y suggested-questions", () => {
    const element = mount({ lang: "en", "suggested-questions": '["Sales today?"]' });
    expect(shadow(element).textContent).toContain("What do you want to know?");
    expect(shadow(element).textContent).toContain("Sales today?");
  });

  it("pregunta con el token del anfitrión y emite askyourdata:answer", async () => {
    const calls: { url: string; auth: string | null; body: string }[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init: RequestInit) => {
        calls.push({
          url,
          auth: (init.headers as Record<string, string>).Authorization,
          body: init.body as string,
        });
        return answer("Vendiste 10.");
      }),
    );
    const element = mount();
    const token = jwt({ exp: 9_999_999_999, ds: "ds-1" });
    element.getToken = async () => token;
    const received: unknown[] = [];
    document.addEventListener("askyourdata:answer", (event) =>
      received.push((event as CustomEvent).detail),
    );

    const textarea = shadow(element).querySelector("textarea") as HTMLTextAreaElement;
    await userEvent.type(textarea, "ventas de hoy{Enter}");

    await waitFor(() => expect(received).toHaveLength(1));
    expect(received[0]).toMatchObject({ text: "Vendiste 10.", conversationId: "c1" });
    expect(calls[0].url).toBe("https://askyourdata.example.com/api/v1/chat/stream");
    expect(calls[0].auth).toBe(`Bearer ${token}`);
    expect(JSON.parse(calls[0].body)).toMatchObject({ datasource_id: "ds-1", message: "ventas de hoy" });
    expect(shadow(element).textContent).toContain("Vendiste 10.");
  });

  it("pide otro token si el servidor responde 401 y sigue la misma conversación", async () => {
    const bodies: Record<string, unknown>[] = [];
    let first = true;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: string, init: RequestInit) => {
        bodies.push(JSON.parse(init.body as string));
        if (bodies.length === 2 && first) {
          first = false;
          return new Response(JSON.stringify({ error: { code: "token_expired" } }), {
            status: 401,
          });
        }
        return answer("ok");
      }),
    );
    const element = mount();
    let n = 0;
    const getToken = vi.fn(async () => jwt({ exp: 9_999_999_999, ds: "ds-1", n: ++n }));
    element.getToken = getToken;

    const textarea = () => shadow(element).querySelector("textarea") as HTMLTextAreaElement;
    await userEvent.type(textarea(), "primera{Enter}");
    await waitFor(() => expect(shadow(element).textContent).toContain("ok"));
    expect(getToken).toHaveBeenCalledTimes(1);

    await userEvent.type(textarea(), "segunda{Enter}");
    await waitFor(() => expect(bodies).toHaveLength(3)); // 401 + reintento
    expect(getToken).toHaveBeenCalledTimes(2);
    expect(bodies[2]).toMatchObject({ conversation_id: "c1", message: "segunda" });
  });

  it("emite askyourdata:error si getToken falla", async () => {
    vi.stubGlobal("fetch", vi.fn());
    const element = mount();
    element.getToken = async () => {
      throw new Error("sin sesión");
    };
    const errors: unknown[] = [];
    element.addEventListener("askyourdata:error", (event) =>
      errors.push((event as CustomEvent).detail),
    );
    const textarea = shadow(element).querySelector("textarea") as HTMLTextAreaElement;
    await userEvent.type(textarea, "hola{Enter}");
    await waitFor(() => expect(errors).toHaveLength(1));
    expect(errors[0]).toMatchObject({ code: "token_error" });
    expect(shadow(element).querySelector('[role="alert"]')).not.toBeNull();
  });

  it("emite askyourdata:clarification y puede ocultar SQL y razonamiento", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        sse([
          ["turn.started", { turn_id: "t2", conversation_id: "c2" }],
          ["step", { id: "s1", label: "Paso interno", status: "done" }],
          [
            "sql",
            {
              sql: "select 1",
              dialect: "sqlite",
              origin: "llm",
              summary_table: null,
              filters_applied: [],
            },
          ],
          ["clarification", { question: "¿Qué periodo?", options: ["Hoy", "Ayer"], slot: "period" }],
          ["turn.completed", { usage: { tokens_in: 1, tokens_out: 1, cost_usd: 0 }, elapsed_ms: 5 }],
        ]),
      ),
    );
    const element = mount({ "show-sql": "false", "show-reasoning": "false" });
    element.getToken = async () => jwt({ exp: 9_999_999_999, ds: "ds-1" });
    const events: unknown[] = [];
    element.addEventListener("askyourdata:clarification", (event) =>
      events.push((event as CustomEvent).detail),
    );
    const textarea = shadow(element).querySelector("textarea") as HTMLTextAreaElement;
    await userEvent.type(textarea, "ventas{Enter}");
    await waitFor(() => expect(events).toHaveLength(1));
    expect(events[0]).toMatchObject({ question: "¿Qué periodo?", options: ["Hoy", "Ayer"] });
    expect(shadow(element).textContent).not.toContain("Paso interno");
    expect(shadow(element).querySelector('button[aria-label="Ver la consulta SQL"]')).toBeNull();
  });
  describe("modal SQL", () => {
    const withSql = (): Response =>
      sse([
        ["turn.started", { turn_id: "t3", conversation_id: "c3" }],
        [
          "sql",
          {
            sql: "select total from ventas",
            dialect: "sqlite",
            origin: "llm",
            summary_table: null,
            filters_applied: [],
          },
        ],
        ["answer", { text: "Vendiste 10." }],
        ["turn.completed", { usage: { tokens_in: 1, tokens_out: 1, cost_usd: 0 }, elapsed_ms: 5 }],
      ]);

    async function ask(attributes: Record<string, string> = {}) {
      vi.stubGlobal(
        "fetch",
        vi.fn(async () => withSql()),
      );
      const element = mount(attributes);
      element.getToken = async () => jwt({ exp: 9_999_999_999, ds: "ds-1" });
      const textarea = shadow(element).querySelector("textarea") as HTMLTextAreaElement;
      await userEvent.type(textarea, "ventas{Enter}");
      await waitFor(() => expect(shadow(element).textContent).toContain("Vendiste 10."));
      return element;
    }

    it("se monta dentro del Shadow DOM, no en document.body, y se cierra", async () => {
      const element = await ask();
      const root = shadow(element);
      await userEvent.click(root.querySelector('button[aria-label="Ver la consulta SQL"]')!);

      const dialog = await waitFor(() => {
        const found = root.querySelector('[role="dialog"]');
        expect(found).not.toBeNull();
        return found as HTMLElement;
      });
      expect(root.querySelector(".askyourdata-root")?.contains(dialog)).toBe(true);
      expect(document.body.querySelector('[role="dialog"]')).toBeNull();
      // El formateador del SQL se carga de forma diferida: espera a que aparezca.
      await waitFor(() => expect(dialog.textContent).toMatch(/SELECT\s+total\s+FROM\s+ventas/));

      await userEvent.click(within(dialog).getByText("Cerrar"));
      await waitFor(() => expect(root.querySelector('[role="dialog"]')).toBeNull());
    });

    it("con show-sql=false no hay icono ni modal ni el SQL en ninguna parte", async () => {
      const element = await ask({ "show-sql": "false" });
      const root = shadow(element);
      expect(root.querySelector('button[aria-label="Ver la consulta SQL"]')).toBeNull();
      expect(root.querySelector('[role="dialog"]')).toBeNull();
      expect(root.textContent).not.toContain("select total");
      expect(document.body.textContent).not.toContain("select total");
    });
  });
});
