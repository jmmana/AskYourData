import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { vi } from "vitest";
import { App } from "@/app/App";
import { setAccessToken } from "./api";

const session = {
  access_token: "jwt",
  expires_in: 900,
  user: { id: "1", email: "ana@example.com", is_admin: true },
};
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });
const failed = (code: string, message: string, status: number) =>
  json({ error: { code, message } }, status);

/** Servidor simulado: `routes` responde por «MÉTODO ruta» y el resto queda vacío. */
function serve(routes: Record<string, (body: Record<string, string>) => Response>) {
  const calls: [string, unknown][] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init: RequestInit = {}) => {
      const key = `${init.method ?? "GET"} ${url.replace("/api/v1", "")}`;
      const body = init.body ? (JSON.parse(String(init.body)) as Record<string, string>) : {};
      calls.push([key, body]);
      return routes[key]?.(body) ?? json([]);
    }),
  );
  return calls;
}

function renderAt(path: string) {
  render(
    <MemoryRouter initialEntries={[path]}>
      <App />
    </MemoryRouter>,
  );
}

const signedIn = {
  "POST /auth/refresh": () => json(session),
  "GET /auth/me": () => json(session.user),
};

afterEach(() => {
  vi.unstubAllGlobals();
  setAccessToken(null);
  localStorage.clear();
});

describe("verificación en dos pasos", () => {
  it("al entrar pide el código después de la contraseña", async () => {
    const calls = serve({
      "POST /auth/refresh": () => failed("not_authenticated", "Sin sesión", 401),
      "POST /auth/login": ({ code }) =>
        code === "123456"
          ? json(session)
          : code
            ? failed("invalid_code", "El código no es correcto o ya se usó.", 401)
            : failed("two_factor_required", "Escribe el código.", 401),
      "GET /auth/me": () => json(session.user),
    });
    renderAt("/login");
    await userEvent.type(await screen.findByLabelText("Correo electrónico"), "ana@example.com");
    await userEvent.type(screen.getByLabelText("Contraseña"), "clave-ana-1");
    await userEvent.click(screen.getByRole("button", { name: "Entrar" }));

    const code = await screen.findByLabelText("Código de verificación");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Contraseña")).not.toBeInTheDocument();
    await userEvent.type(code, "000000");
    await userEvent.click(screen.getByRole("button", { name: "Entrar" }));
    expect(await screen.findByText("El código no es correcto o ya se usó.")).toBeInTheDocument();

    await userEvent.clear(code);
    await userEvent.type(code, "123456");
    await userEvent.click(screen.getByRole("button", { name: "Entrar" }));
    expect(await screen.findByRole("button", { name: "Cerrar sesión" })).toBeInTheDocument();
    expect(calls.filter(([key]) => key === "POST /auth/login").at(-1)?.[1]).toEqual({
      email: "ana@example.com",
      password: "clave-ana-1",
      code: "123456",
    });
  });

  it("se activa con la contraseña, el QR y un código, y entrega los de recuperación", async () => {
    const calls = serve({
      ...signedIn,
      "GET /auth/two-factor": () => json({ enabled: false, recovery_codes_left: 0 }),
      "POST /auth/two-factor/start": () =>
        json({ secret: "CLAVEDEPRUEBA", uri: "otpauth://totp/prueba" }),
      "POST /auth/two-factor/enable": () => json({ recovery_codes: ["aaaa-bbbb-cccc"] }),
    });
    renderAt("/usuarios");
    await userEvent.click(await screen.findByRole("button", { name: "Verificación en dos pasos" }));
    await userEvent.type(await screen.findByLabelText("Tu contraseña"), "clave-ana-1");
    await userEvent.click(screen.getByRole("button", { name: "Activar" }));

    expect(await screen.findByTitle("Código QR para la app autenticadora")).toBeInTheDocument();
    expect(screen.getByText("CLAVEDEPRUEBA")).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("Código de verificación"), "123456");
    await userEvent.click(screen.getByRole("button", { name: "Confirmar" }));

    expect(await screen.findByText("aaaa-bbbb-cccc")).toBeInTheDocument();
    expect(calls).toContainEqual(["POST /auth/two-factor/start", { password: "clave-ana-1" }]);
    expect(calls).toContainEqual(["POST /auth/two-factor/enable", { code: "123456" }]);
  });

  it("activa, se quita con la contraseña y un código", async () => {
    let enabled = true;
    const calls = serve({
      ...signedIn,
      "GET /auth/two-factor": () => json({ enabled, recovery_codes_left: enabled ? 7 : 0 }),
      "POST /auth/two-factor/disable": () => {
        enabled = false;
        return new Response(null, { status: 204 });
      },
    });
    renderAt("/usuarios");
    await userEvent.click(await screen.findByRole("button", { name: "Verificación en dos pasos" }));
    expect(await screen.findByText(/Te quedan 7 códigos/)).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("Tu contraseña"), "clave-ana-1");
    await userEvent.type(screen.getByLabelText("Código de verificación"), "123456");
    await userEvent.click(screen.getByRole("button", { name: "Desactivar" }));

    expect(await screen.findByRole("button", { name: "Activar" })).toBeInTheDocument();
    expect(calls).toContainEqual([
      "POST /auth/two-factor/disable",
      { password: "clave-ana-1", code: "123456" },
    ]);
  });

  it("quien administra se la quita a otra persona y no a sí mismo", async () => {
    const user = (id: string, email: string) => ({ id, email, is_admin: false, grants: [] });
    const calls = serve({
      ...signedIn,
      "GET /users": () => json([user("1", "ana@example.com"), user("2", "luis@example.com")]),
      "GET /two-factor": () => json(["1", "2"]),
      "DELETE /two-factor/2": () => new Response(null, { status: 204 }),
    });
    renderAt("/usuarios");
    await userEvent.click(
      await screen.findByRole("button", { name: "Quitar los dos pasos de luis@example.com" }),
    );
    expect(
      screen.queryByRole("button", { name: "Quitar los dos pasos de ana@example.com" }),
    ).not.toBeInTheDocument();
    await userEvent.click(await screen.findByRole("button", { name: "Quitar" }));
    await vi.waitFor(() => expect(calls.map(([key]) => key)).toContain("DELETE /two-factor/2"));
  });
});
