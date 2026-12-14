// Subconjunto mínimo de Markdown para la respuesta del modelo: negrita, cursiva, código en línea,
// listas (con o sin número, anidadas por sangría), títulos (como texto en negrita), párrafos y
// saltos de línea. No hay HTML ni enlaces: todo lo demás queda como texto, y React lo escapa.

export type Inline =
  | { type: "text"; value: string }
  | { type: "code"; value: string }
  | { type: "strong"; children: Inline[] }
  | { type: "em"; children: Inline[] };

/** Una línea de texto ya convertida en fragmentos. */
export type Line = Inline[];

export interface ListItem {
  lines: Line[];
  /** Listas anidadas dentro del elemento. */
  children: ListBlock[];
}

export interface ListBlock {
  type: "list";
  ordered: boolean;
  start: number;
  items: ListItem[];
}

export type Block =
  | { type: "paragraph"; lines: Line[] }
  | { type: "heading"; line: Line }
  | ListBlock;

const LIST_RE = /^([ \t]*)([-*+]|(\d{1,9})[.)])[ \t]+(.*)$/;
const HEADING_RE = /^[ \t]{0,3}#{1,6}[ \t]+(.*)$/;
const ESCAPABLE = "\\`*_#-+.!()[]{}<>|~";
const WHITESPACE_RE = /\s/;
const WORD_RE = /[\p{L}\p{N}]/u;

function isWhitespace(char: string | undefined): boolean {
  return char === undefined || WHITESPACE_RE.test(char);
}

function isWordChar(char: string | undefined): boolean {
  return char !== undefined && WORD_RE.test(char);
}

function runLength(text: string, index: number, char: string): number {
  let end = index;
  while (text[end] === char) end++;
  return end - index;
}

/** Busca el cierre de `char` repetido `size` veces; salta código y escapes. -1 si no hay. */
function findClose(text: string, from: number, char: string, size: number): number {
  let i = from;
  while (i < text.length) {
    const current = text[i];
    if (current === "\\") {
      i += 2;
      continue;
    }
    if (current === "`") {
      const end = text.indexOf("`", i + 1);
      i = end === -1 ? i + 1 : end + 1;
      continue;
    }
    if (current !== char) {
      i++;
      continue;
    }
    const run = runLength(text, i, char);
    // Una cursiva cierra con una racha impar (`*` o `***`); una negrita, con dos o más.
    const fits = size === 1 ? run % 2 === 1 : run >= 2;
    const closeAt = i + run - size;
    const before = text[i - 1];
    const after = text[i + run];
    const canClose =
      fits &&
      closeAt > from &&
      !isWhitespace(before) &&
      // `_` dentro de una palabra (p. ej. `ventas_netas`) no es cursiva.
      (char !== "_" || !isWordChar(after));
    if (canClose) return closeAt;
    i += run;
  }
  return -1;
}

/** Convierte una línea de texto en fragmentos en línea. */
export function parseInline(text: string): Inline[] {
  const out: Inline[] = [];
  // Marcas sin cierre posible más adelante: no se vuelven a buscar (evita un coste cuadrático).
  const unclosed = new Set<string>();
  let buffer = "";
  const flush = () => {
    if (buffer) out.push({ type: "text", value: buffer });
    buffer = "";
  };

  let i = 0;
  while (i < text.length) {
    const char = text[i];
    if (char === "\\" && i + 1 < text.length && ESCAPABLE.includes(text[i + 1])) {
      buffer += text[i + 1];
      i += 2;
      continue;
    }
    if (char === "`") {
      const end = text.indexOf("`", i + 1);
      if (end > i + 1) {
        flush();
        out.push({ type: "code", value: text.slice(i + 1, end) });
        i = end + 1;
        continue;
      }
    }
    if (char === "*" || char === "_") {
      const size = runLength(text, i, char) >= 2 ? 2 : 1;
      const canOpen =
        !isWhitespace(text[i + size]) && (char !== "_" || !isWordChar(text[i - 1]));
      const key = char.repeat(size);
      const end = canOpen && !unclosed.has(key) ? findClose(text, i + size, char, size) : -1;
      if (canOpen && end === -1) unclosed.add(key);
      if (end !== -1) {
        flush();
        const children = parseInline(text.slice(i + size, end));
        out.push(size === 2 ? { type: "strong", children } : { type: "em", children });
        i = end + size;
        continue;
      }
    }
    buffer += char;
    i++;
  }
  flush();
  return out;
}

/** `## Título ##` → `Título`; `C#` se queda como está. */
function withoutClosingHashes(title: string): string {
  const text = title.trimEnd();
  let end = text.length;
  while (end > 0 && text[end - 1] === "#") end--;
  return end === 0 || isWhitespace(text[end - 1]) ? text.slice(0, end).trimEnd() : text;
}

function indentOf(spaces: string): number {
  return spaces.replace(/\t/g, "    ").length;
}

/** Convierte el texto del modelo en bloques. Nunca falla: lo que no reconoce queda como texto. */
export function parseMarkdown(source: string): Block[] {
  const blocks: Block[] = [];
  // Listas abiertas, de la más externa a la más interna, con la sangría de su marcador.
  let open: { indent: number; list: ListBlock }[] = [];
  let paragraph: Line[] | null = null;

  for (const raw of source.replace(/\r\n?/g, "\n").split("\n")) {
    if (!raw.trim()) {
      // Una línea en blanco cierra el párrafo, pero no la lista: el elemento siguiente la continúa.
      paragraph = null;
      continue;
    }

    const item = LIST_RE.exec(raw);
    if (item) {
      paragraph = null;
      const indent = indentOf(item[1]);
      const ordered = item[3] !== undefined;
      const entry: ListItem = { lines: [parseInline(item[4].trim())], children: [] };
      while (open.length > 0 && open[open.length - 1].indent > indent) open.pop();
      const top = open[open.length - 1];
      if (top && top.indent === indent && top.list.ordered === ordered) {
        top.list.items.push(entry);
        continue;
      }
      const list: ListBlock = {
        type: "list",
        ordered,
        start: ordered ? Number(item[3]) : 1,
        items: [entry],
      };
      if (top && top.indent < indent) {
        // Más sangría que la lista abierta: es una lista anidada en su último elemento.
        top.list.items[top.list.items.length - 1].children.push(list);
        open.push({ indent, list });
      } else {
        // Misma sangría pero otro tipo de lista (o ninguna abierta): una lista hermana.
        if (top) open.pop();
        const parent = open[open.length - 1];
        if (parent) parent.list.items[parent.list.items.length - 1].children.push(list);
        else blocks.push(list);
        open.push({ indent, list });
      }
      continue;
    }

    const line = raw.trim();
    // Texto con sangría tras un elemento de lista: continúa ese elemento en otra línea.
    if (open.length > 0 && /^[ \t]/.test(raw)) {
      const list = open[open.length - 1].list;
      list.items[list.items.length - 1].lines.push(parseInline(line));
      continue;
    }
    open = [];

    const heading = HEADING_RE.exec(raw);
    if (heading) {
      paragraph = null;
      blocks.push({ type: "heading", line: parseInline(withoutClosingHashes(heading[1])) });
      continue;
    }

    if (paragraph) {
      paragraph.push(parseInline(line));
    } else {
      paragraph = [parseInline(line)];
      blocks.push({ type: "paragraph", lines: paragraph });
    }
  }
  return blocks;
}

function inlineText(nodes: Inline[]): string {
  return nodes
    .map((node) =>
      node.type === "text" || node.type === "code" ? node.value : inlineText(node.children),
    )
    .join("");
}

/** Texto plano, sin marcas: para etiquetas accesibles (`aria-label`). */
export function markdownToPlainText(source: string): string {
  const lines: string[] = [];
  const walk = (blocks: Block[]) => {
    for (const block of blocks) {
      if (block.type === "heading") lines.push(inlineText(block.line));
      else if (block.type === "paragraph") lines.push(...block.lines.map(inlineText));
      else
        for (const item of block.items) {
          lines.push(...item.lines.map(inlineText));
          walk(item.children);
        }
    }
  };
  walk(parseMarkdown(source));
  return lines.join(" ");
}
