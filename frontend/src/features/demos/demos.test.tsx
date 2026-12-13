import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { vi } from "vitest";
import { setAccessToken } from "@/features/auth/api";
import { I18nProvider } from "@/lib/i18n";
import { DemoOnboarding } from "./DemoOnboarding";

const DEMOS = [
  {
    id: "ventas",
    name: "Ventas",
    description: "Tienda pequeña.",
    tables: 7,
    approx_size_mb: 2,
    approx_seconds: 5,
    uses_internet: false,
    status: "available",
    datasource_id: null,
  },
  {
    id: "omnicanal",
    name: "Comercio omnicanal",
    description: "Tienda grande.",
    tables: 18,
    approx_size_mb: 20,
    approx_seconds: 12,
    uses_internet: false,
    status: "available",
    datasource_id: null,
  },
];

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status });
}

function setup(post: () => Response | Promise<Response>) {
  setAccessToken("jwt");
  const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
    if (url === "/api/v1/demos" && !init?.method) return json(DEMOS);
    if (url.startsWith("/api/v1/demos/")) return post();
    return json([]);
  });
  vi.stubGlobal("fetch", fetchMock);
  const onLoaded = vi.fn();
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <I18nProvider>
      <QueryClientProvider client={client}>
        <MemoryRouter>
          <DemoOnboarding onLoaded={onLoaded} />
        </MemoryRouter>
      </QueryClientProvider>
    </I18nProvider>,
  );
  return { fetchMock, onLoaded };
}

afterEach(() => {
  vi.unstubAllGlobals();
  setAccessToken(null);
});

describe("pantalla de primer uso", () => {
  it("ofrece las demos con tamaño, duración y aviso de que no usa internet", async () => {
    setup(() => json({}));
    expect(await screen.findByRole("heading", { name: "¿Cargar datos de ejemplo?" })).toBeVisible();
    expect(await screen.findByText("≈ 2 MB")).toBeInTheDocument();
    expect(screen.getByText("≈ 20 MB")).toBeInTheDocument();
    expect(screen.getByText("≈ 5 s")).toBeInTheDocument();
    expect(screen.getAllByText(/No usa internet/)).toHaveLength(2);
    expect(screen.getByRole("button", { name: "Cargar «Comercio omnicanal»" })).toBeEnabled();
    expect(screen.getByRole("link", { name: "Conectar mi propia base" })).toHaveAttribute(
      "href",
      "/fuentes-de-datos",
    );
  });

  it("muestra el progreso y avisa con la fuente creada al terminar", async () => {
    let finish: (r: Response) => void = () => {};
    const { fetchMock, onLoaded } = setup(() => new Promise<Response>((r) => (finish = r)));
    await userEvent.click(await screen.findByRole("button", { name: "Cargar «Ventas»" }));

    expect(await screen.findByText(/Generando los datos de ejemplo/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Cargar «Comercio omnicanal»" })).toBeDisabled();
    const post = fetchMock.mock.calls.find(([, init]) => init?.method === "POST");
    expect(post?.[0]).toBe("/api/v1/demos/ventas");

    finish(json({ datasource_id: "ds-1" }, 201));
    await vi.waitFor(() => expect(onLoaded).toHaveBeenCalledWith("ds-1"));
  });

  it("muestra el error y permite reintentar", async () => {
    let calls = 0;
    const { onLoaded } = setup(() => {
      calls += 1;
      return calls === 1 ? json({ error: { code: "x", message: "boom" } }, 500) : json({ datasource_id: "ds-2" });
    });
    await userEvent.click(await screen.findByRole("button", { name: "Cargar «Ventas»" }));
    expect(await screen.findByText(/No se pudo cargar la demo/)).toBeInTheDocument();
    expect(onLoaded).not.toHaveBeenCalled();

    await userEvent.click(screen.getByRole("button", { name: "Reintentar" }));
    await vi.waitFor(() => expect(onLoaded).toHaveBeenCalledWith("ds-2"));
  });
});
