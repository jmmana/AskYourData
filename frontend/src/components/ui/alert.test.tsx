import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Alert } from "./alert";

describe("Alert", () => {
  it("usa role=alert por defecto y las clases de la variante de error", () => {
    render(
      <Alert variant="error" className="text-sm">
        No se pudo guardar.
      </Alert>,
    );
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("No se pudo guardar.");
    expect(alert).toHaveClass("text-destructive", "text-sm");
    expect(alert.tagName).toBe("P");
  });

  it("la variante de información usa role=status", () => {
    render(<Alert variant="info">Guardado.</Alert>);
    expect(screen.getByRole("status")).toHaveClass("text-muted-foreground");
  });

  it("permite elegir elemento y role, y conserva aria-label", () => {
    render(
      <Alert as="ul" variant="warning" role="alert" aria-label="Advertencias">
        <li>Una</li>
      </Alert>,
    );
    const list = screen.getByRole("alert", { name: "Advertencias" });
    expect(list.tagName).toBe("UL");
    expect(list).toHaveClass("text-amber-700");
  });

  it("variante errorBox y role explícito sin variante", () => {
    render(
      <>
        <Alert variant="errorBox">Caja</Alert>
        <Alert as="div" role="status">
          Sin variante
        </Alert>
      </>,
    );
    expect(screen.getByRole("alert")).toHaveClass(
      "border-destructive",
      "rounded-md",
      "p-3",
    );
    expect(screen.getByRole("status")).toHaveTextContent("Sin variante");
  });
});
