import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { vi } from "vitest";
import { App } from "@/app/App";
import { getAccessToken, setAccessToken } from "./api";

const session = {
  access_token: "jwt-en-memoria",
  expires_in: 900,
  user: { id: "1", email: "ana@example.com", is_admin: false },
};

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status });
}

function renderAt(path: string) {
  render(
    <MemoryRouter initialEntries={[path]}>
      <App />
    </MemoryRouter>,
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
  setAccessToken(null);
  localStorage.clear();
});

describe("autenticación", () => {
  it("sin sesión redirige al login", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => json({ error: { message: "No hay sesión activa." } }, 401)),
    );

    renderAt("/chat");

    expect(await screen.findByRole("heading", { name: "Iniciar sesión" })).toBeInTheDocument();
  });

  it("si /auth/me responde 401 trata la sesión como cerrada y vuelve al login", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) =>
        url.endsWith("/auth/me")
          ? json({ error: { message: "Sesión inválida." } }, 401)
          : json(session),
      ),
    );

    renderAt("/chat");

    expect(await screen.findByRole("heading", { name: "Iniciar sesión" })).toBeInTheDocument();
    expect(getAccessToken()).toBeNull();
  });

  it("al cargar la sesión pide /auth/me una sola vez", async () => {
    const fetchMock = vi.fn(async (url: string) =>
      url.endsWith("/auth/me") ? json(session.user) : json(session),
    );
    vi.stubGlobal("fetch", fetchMock);

    renderAt("/chat");
    await screen.findByRole("heading", { level: 1, name: "Chat" });

    const meCalls = fetchMock.mock.calls.filter(([url]) => url.endsWith("/auth/me"));
    expect(meCalls).toHaveLength(1);
  });

  it("inicia sesión, guarda el token solo en memoria y entra a la app", async () => {
    const fetchMock = vi.fn(async (url: string) => {
      if (url.endsWith("/refresh")) return json({}, 401);
      return url.endsWith("/auth/me") ? json(session.user) : json(session);
    });
    vi.stubGlobal("fetch", fetchMock);
    renderAt("/chat");

    await userEvent.type(await screen.findByLabelText("Correo electrónico"), "ana@example.com");
    await userEvent.type(screen.getByLabelText("Contraseña"), "clave");
    await userEvent.click(screen.getByRole("button", { name: "Entrar" }));

    expect(await screen.findByRole("heading", { level: 1, name: "Chat" })).toBeInTheDocument();
    expect(getAccessToken()).toBe("jwt-en-memoria");
    expect(localStorage.length).toBe(0);
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/v1/auth/login",
      expect.objectContaining({ method: "POST" }),
    );
  });

  it("muestra el error cuando las credenciales son incorrectas", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => json({ error: { message: "Correo o contraseña incorrectos." } }, 401)),
    );
    renderAt("/login");

    await userEvent.type(await screen.findByLabelText("Correo electrónico"), "ana@example.com");
    await userEvent.type(screen.getByLabelText("Contraseña"), "mala");
    await userEvent.click(screen.getByRole("button", { name: "Entrar" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Correo o contraseña incorrectos.");
  });

  it("quien entra después no ve los resultados de la sesión anterior", async () => {
    let email = "ana@example.com";
    const question = { id: "q1", name: "Ventas", datasource_id: "ds1", kind: "metric" };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        const user = { ...session.user, email };
        if (url.endsWith("/auth/me")) return json(user);
        if (url.endsWith("/auth/logout")) return new Response(null, { status: 204 });
        if (url.includes("/auth/")) return json({ ...session, user });
        if (url.endsWith("/dashboards"))
          return json([
            {
              id: "b1",
              name: "Equipo",
              question_ids: ["q1"],
              questions: [question],
              shared: true,
              is_owner: false,
              owner: "luis@example.com",
              hidden_panels: 0,
            },
          ]);
        if (url.endsWith("/api/v1/chat"))
          return json({ status: "answered", answer: `Cifras de ${email}` });
        return json(url.endsWith("/metrics") ? { metrics: [] } : []);
      }),
    );
    renderAt("/tableros");
    expect(await screen.findByText("Cifras de ana@example.com")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Cerrar sesión" }));
    email = "eva@example.com";
    await userEvent.type(await screen.findByLabelText("Correo electrónico"), email);
    await userEvent.type(screen.getByLabelText("Contraseña"), "clave");
    await userEvent.click(screen.getByRole("button", { name: "Entrar" }));
    await userEvent.click(await screen.findByRole("link", { name: "Tableros" }));

    expect(await screen.findByText("Cifras de eva@example.com")).toBeInTheDocument();
    expect(screen.queryByText("Cifras de ana@example.com")).not.toBeInTheDocument();
  });

  it("ofrece solo los proveedores configurados y explica por qué no se pudo entrar", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) =>
        url.endsWith("/auth/oidc")
          ? json([
              { id: "google", name: "Google" },
              { id: "oidc", name: "Mi empresa" },
            ])
          : json({ error: { message: "No hay sesión activa." } }, 401),
      ),
    );
    renderAt("/login?sso_error=sso_no_account");

    expect(await screen.findByRole("link", { name: "Continuar con Google" })).toHaveAttribute(
      "href",
      "/api/v1/auth/oidc/google/start",
    );
    expect(screen.getByRole("link", { name: "Continuar con Mi empresa" })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /Microsoft/ })).not.toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("Esa cuenta no tiene acceso.");
  });

  it("cambia la contraseña propia y sigue con la sesión nueva", async () => {
    const sent: unknown[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        if (url.endsWith("/auth/password")) {
          sent.push(JSON.parse(init?.body as string));
          return sent.length === 1
            ? json({ error: { message: "La contraseña actual no es correcta." } }, 403)
            : json({ ...session, access_token: "jwt-nuevo" });
        }
        return json(url.endsWith("/auth/me") ? session.user : session);
      }),
    );
    renderAt("/chat");
    await userEvent.click(await screen.findByRole("button", { name: "Cambiar contraseña" }));
    await userEvent.type(screen.getByLabelText("Contraseña actual"), "vieja-123");
    await userEvent.type(screen.getByLabelText("Contraseña nueva"), "nueva-123");
    await userEvent.type(screen.getByLabelText("Repite la contraseña nueva"), "otra-1234");
    const submit = screen.getByRole("button", { name: "Cambiar" });
    await userEvent.click(submit);
    expect(screen.getByRole("alert")).toHaveTextContent("no coinciden");
    expect(sent).toEqual([]);

    await userEvent.clear(screen.getByLabelText("Repite la contraseña nueva"));
    await userEvent.type(screen.getByLabelText("Repite la contraseña nueva"), "nueva-123");
    await userEvent.click(submit);
    expect(await screen.findByText("La contraseña actual no es correcta.")).toBeInTheDocument();
    await userEvent.click(submit);
    expect(await screen.findByText(/Contraseña cambiada/)).toBeInTheDocument();
    expect(sent[1]).toEqual({ current_password: "vieja-123", new_password: "nueva-123" });
    expect(getAccessToken()).toBe("jwt-nuevo");
  });

  it("cerrar sesión vuelve al login y descarta el token", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) =>
        url.endsWith("/logout")
          ? new Response(null, { status: 204 })
          : json(url.endsWith("/auth/me") ? session.user : session),
      ),
    );
    renderAt("/chat");

    await userEvent.click(await screen.findByRole("button", { name: /Cerrar sesión/ }));

    expect(await screen.findByRole("heading", { name: "Iniciar sesión" })).toBeInTheDocument();
    expect(getAccessToken()).toBeNull();
  });

  it("permite mostrar u ocultar la contraseña y muestra el panel animado", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => json({ error: { message: "No hay sesión activa." } }, 401)),
    );
    renderAt("/login");

    const passwordInput = await screen.findByLabelText("Contraseña");
    expect(passwordInput).toHaveAttribute("type", "password");

    await userEvent.click(screen.getByRole("button", { name: "Mostrar contraseña" }));
    expect(passwordInput).toHaveAttribute("type", "text");

    await userEvent.click(screen.getByRole("button", { name: "Ocultar contraseña" }));
    expect(passwordInput).toHaveAttribute("type", "password");

    expect(screen.getByText("Pregúntale a tus datos.")).toBeInTheDocument();
    expect(screen.getByText("text-to-SQL conversacional · open source")).toBeInTheDocument();
    // Sin proveedores configurados no se ofrece ninguno.
    expect(screen.queryByText(/Continuar con/)).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "¿Olvidaste tu contraseña?" }));
    expect(screen.getByRole("heading", { name: "Recuperar contraseña" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Entendido" }));
  });
});
