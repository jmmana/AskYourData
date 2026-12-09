import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import {
  Table,
  TableBody,
  TableCaption,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "./table";

describe("Table", () => {
  it("renderiza una tabla accesible y conserva className y scope", () => {
    render(
      <Table className="w-full">
        <TableCaption className="sr-only">Historial</TableCaption>
        <TableHeader>
          <TableRow>
            <TableHead scope="col" className="py-2">
              Versión
            </TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          <TableRow className="border-b">
            <TableCell className="px-3">v1</TableCell>
          </TableRow>
        </TableBody>
      </Table>,
    );
    const table = screen.getByRole("table", { name: "Historial" });
    expect(table).toHaveClass("w-full");
    const head = screen.getByRole("columnheader", { name: "Versión" });
    expect(head).toHaveAttribute("scope", "col");
    expect(head).toHaveClass("py-2");
    expect(screen.getByRole("cell", { name: "v1" })).toHaveClass("px-3");
    expect(screen.getAllByRole("row")).toHaveLength(2);
  });
});
