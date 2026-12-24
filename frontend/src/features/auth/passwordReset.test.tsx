import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { vi } from "vitest";
import { App } from "@/app/App";

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });

function serve(enabled: boolean, reset: () => Response = () => new Response(null, { status: 204 })) {
  const sent: [string, unknown][] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init: RequestInit = {}) => {
      const path = url.replace("/api/v1/auth/", "");
      if (init.method === "POST" && init.body) sent.push([path, JSON.parse(String(init.body))]);
      if (path === "password/reset") return reset();
      if (path === "password/forgot")
        return init.method === "POST" ? new Response(null, { status: 202 }) : json({ enabled });
      if (path === "oidc") return json([]);
      return json({ error: { message: "Sin sesión" } }, 401);
    }),
  );
  return sent;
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
  localStorage.clear();
});

describe("recuperar la contraseña", () => {
  it("envía el enlace al correo ya escrito", async () => {
    const sent = serve(true);
    renderAt("/login");
    await userEvent.type(await screen.findByLabelText("Correo electrónico"), "ana@example.com");
    await userEvent.click(screen.getByRole("button", { name: "¿Olvidaste tu contraseña?" }));
    await userEvent.click(await screen.findByRole("button", { name: "Enviar enlace" }));
    expect(await screen.findByText(/Si ese correo tiene cuenta/)).toBeInTheDocument();
    expect(sent).toContainEqual(["password/forgot", { email: "ana@example.com" }]);
  });

  it("sin servidor de correo dice a quién pedírsela", async () => {
    serve(false);
    renderAt("/login");
    await userEvent.click(await screen.findByRole("button", { name: "¿Olvidaste tu contraseña?" }));
    expect(await screen.findByRole("dialog")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Enviar enlace" })).not.toBeInTheDocument();
  });

  it("el enlace cambia la contraseña y lleva a entrar", async () => {
    const sent = serve(true);
    renderAt("/restablecer#token-de-prueba");
    await userEvent.type(await screen.findByLabelText("Contraseña nueva"), "clave-nueva-1");
    await userEvent.type(screen.getByLabelText("Repite la contraseña nueva"), "otra");
    await userEvent.click(screen.getByRole("button", { name: "Cambiar" }));
    expect(screen.getByText("Las dos contraseñas nuevas no coinciden.")).toBeInTheDocument();
    expect(sent).toEqual([]);

    await userEvent.clear(screen.getByLabelText("Repite la contraseña nueva"));
    await userEvent.type(screen.getByLabelText("Repite la contraseña nueva"), "clave-nueva-1");
    await userEvent.click(screen.getByRole("button", { name: "Cambiar" }));
    expect(await screen.findByText(/Contraseña cambiada/)).toBeInTheDocument();
    expect(sent).toEqual([
      ["password/reset", { token: "token-de-prueba", new_password: "clave-nueva-1" }],
    ]);
  });

  it("explica por qué no sirve un enlace vencido o incompleto", async () => {
    serve(true, () => json({ error: { message: "El enlace ya se usó o venció." } }, 400));
    renderAt("/restablecer#viejo");
    await userEvent.type(await screen.findByLabelText("Contraseña nueva"), "clave-nueva-1");
    await userEvent.type(screen.getByLabelText("Repite la contraseña nueva"), "clave-nueva-1");
    await userEvent.click(screen.getByRole("button", { name: "Cambiar" }));
    expect(await screen.findByText("El enlace ya se usó o venció.")).toBeInTheDocument();
  });
});
