import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Markdown } from "../Markdown";
import { markdownToPlainText, parseInline, parseMarkdown } from "../parseMarkdown";

const text = (value: string) => ({ type: "text", value });

describe("parseInline", () => {
  it("negrita, cursiva y código", () => {
    expect(parseInline("**a** y *b*, _c_ o `d`")).toEqual([
      { type: "strong", children: [text("a")] },
      text(" y "),
      { type: "em", children: [text("b")] },
      text(", "),
      { type: "em", children: [text("c")] },
      text(" o "),
      { type: "code", value: "d" },
    ]);
  });

  it("anida cursiva dentro de negrita y al revés", () => {
    expect(parseInline("**a *b* c**")).toEqual([
      { type: "strong", children: [text("a "), { type: "em", children: [text("b")] }, text(" c")] },
    ]);
    expect(parseInline("*a **b** c*")).toEqual([
      { type: "em", children: [text("a "), { type: "strong", children: [text("b")] }, text(" c")] },
    ]);
    expect(parseInline("***x***")).toEqual([
      { type: "strong", children: [{ type: "em", children: [text("x")] }] },
    ]);
  });

  it("deja como texto lo que no es una marca", () => {
    expect(parseInline("ventas_netas_total y monto_neto")).toEqual([
      text("ventas_netas_total y monto_neto"),
    ]);
    expect(parseInline("2 * 3 * 4")).toEqual([text("2 * 3 * 4")]);
    expect(parseInline("**sin cerrar")).toEqual([text("**sin cerrar")]);
    expect(parseInline("\\*literal\\*")).toEqual([text("*literal*")]);
  });

  it("no se vuelve lento con muchas marcas sin cerrar", () => {
    const started = performance.now();
    parseInline("*a _b **c ".repeat(5000));
    expect(performance.now() - started).toBeLessThan(1000);
  });

  it("el código no se interpreta por dentro", () => {
    expect(parseInline("`SUM(*) **x**`")).toEqual([{ type: "code", value: "SUM(*) **x**" }]);
  });
});

describe("parseMarkdown", () => {
  it("párrafos con línea en blanco y saltos de línea dentro del párrafo", () => {
    const blocks = parseMarkdown("Uno\ndos\n\nTres");
    expect(blocks).toEqual([
      { type: "paragraph", lines: [[text("Uno")], [text("dos")]] },
      { type: "paragraph", lines: [[text("Tres")]] },
    ]);
  });

  it("listas con viñetas y numeradas; una línea en blanco entre elementos no corta la lista", () => {
    const blocks = parseMarkdown("- a\n* b\n+ c\n\n3. x\n\n4) y");
    expect(blocks).toHaveLength(2);
    expect(blocks[0]).toMatchObject({ type: "list", ordered: false });
    expect(blocks[0].type === "list" && blocks[0].items).toHaveLength(3);
    expect(blocks[1]).toMatchObject({ type: "list", ordered: true, start: 3 });
    expect(blocks[1].type === "list" && blocks[1].items).toHaveLength(2);
  });

  it("anida listas por sangría y continúa un elemento con texto sangrado", () => {
    const [list] = parseMarkdown("1. Canal\n   - Norte\n   - Sur\n2. Otro\n   sigue aquí");
    expect(list).toMatchObject({ type: "list", ordered: true });
    if (list.type !== "list") throw new Error("se esperaba una lista");
    expect(list.items[0].children[0]).toMatchObject({ type: "list", ordered: false });
    expect(list.items[0].children[0].items).toHaveLength(2);
    expect(list.items[1].lines).toEqual([[text("Otro")], [text("sigue aquí")]]);
  });

  it("un texto sin sangría después de la lista empieza un párrafo", () => {
    const blocks = parseMarkdown("- a\nTotal: 5");
    expect(blocks.map((b) => b.type)).toEqual(["list", "paragraph"]);
  });

  it("títulos como texto destacado", () => {
    expect(parseMarkdown("## Resumen ##")).toEqual([{ type: "heading", line: [text("Resumen")] }]);
    expect(parseMarkdown("### Ventas en C#")).toEqual([
      { type: "heading", line: [text("Ventas en C#")] },
    ]);
  });
});

describe("Markdown", () => {
  it("pinta la respuesta del modelo sin asteriscos", () => {
    const { container } = render(
      <Markdown
        text={
          "En 2026 (al 14 dic), las ventas netas fueron:\n\n" +
          "**MAYORISTA:** Bogotá Andino ($50.198.644.169)\n" +
          "**TIENDA:** Bogotá Andino ($24.807.596.135)"
        }
      />,
    );
    expect(container.textContent).not.toContain("*");
    expect(screen.getByText("MAYORISTA:").tagName).toBe("STRONG");
    expect(screen.getByText("TIENDA:").tagName).toBe("STRONG");
    expect(container.querySelectorAll("p")).toHaveLength(2);
    expect(container.querySelectorAll("br")).toHaveLength(1);
  });

  it("pinta listas numeradas con su inicio y listas con viñetas", () => {
    render(<Markdown text={"2. **Norte**: 5\n3. Sur: 20\n\n- `ventas`\n- _nota_"} />);
    const [ordered, bullets] = screen.getAllByRole("list");
    expect(ordered.tagName).toBe("OL");
    expect(ordered).toHaveAttribute("start", "2");
    expect(within(ordered).getAllByRole("listitem")).toHaveLength(2);
    expect(bullets.tagName).toBe("UL");
    expect(within(bullets).getByText("ventas").tagName).toBe("CODE");
    expect(within(bullets).getByText("nota").tagName).toBe("EM");
  });

  it("no interpreta HTML ni enlaces", () => {
    const { container } = render(
      <Markdown text={'<img src=x onerror="alert(1)"> [aquí](javascript:alert(1)) <b>x</b>'} />,
    );
    expect(container.querySelector("img, a, b, script")).toBeNull();
    expect(container.textContent).toContain('<img src=x onerror="alert(1)">');
    expect(container.textContent).toContain("[aquí](javascript:alert(1))");
  });
});

describe("markdownToPlainText", () => {
  it("quita las marcas para usar el texto como etiqueta", () => {
    expect(markdownToPlainText("¿De **qué** periodo?\n- *este* mes")).toBe("¿De qué periodo? este mes");
  });
});
