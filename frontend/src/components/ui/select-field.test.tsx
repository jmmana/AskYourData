import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { SelectField } from "./select-field";

describe("SelectField", () => {
  it("muestra opciones, grupos y atributos de accesibilidad", () => {
    render(
      <SelectField
        aria-label="Fuente"
        aria-describedby="ayuda"
        className="x"
        defaultValue="b"
        options={[
          { value: "a", label: "Uno" },
          { value: "off", label: "Apagada", disabled: true },
        ]}
        groups={[{ label: "Grupo", options: [{ value: "b", label: "Dos" }] }]}
      />,
    );
    const select = screen.getByRole("combobox", { name: "Fuente" });
    expect(select).toHaveAttribute("aria-describedby", "ayuda");
    expect(select).toHaveClass("x");
    expect(select).toHaveValue("b");
    expect(screen.getByRole("option", { name: "Apagada" })).toBeDisabled();
    expect(screen.getByRole("group", { name: "Grupo" })).toBeInTheDocument();
  });

  it("acepta hijos y notifica el cambio", async () => {
    const onChange = vi.fn();
    render(
      <SelectField aria-label="Rol" value="" onChange={onChange}>
        <option value="">Sin acceso</option>
        <option value="admin">admin</option>
      </SelectField>,
    );
    await userEvent.selectOptions(screen.getByLabelText("Rol"), "admin");
    expect(onChange).toHaveBeenCalledTimes(1);
  });

  it("respeta disabled", () => {
    render(<SelectField aria-label="X" disabled options={[]} />);
    expect(screen.getByLabelText("X")).toBeDisabled();
  });
});
