import { Fragment, useMemo } from "react";
import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import { parseMarkdown } from "./parseMarkdown";
import type { Block, Inline, Line, ListBlock } from "./parseMarkdown";

function renderInline(nodes: Inline[]): ReactNode {
  return nodes.map((node, index) => {
    switch (node.type) {
      case "text":
        return <Fragment key={index}>{node.value}</Fragment>;
      case "code":
        return (
          <code key={index} className="rounded bg-muted px-1 py-0.5 font-mono text-[0.9em]">
            {node.value}
          </code>
        );
      case "strong":
        return (
          <strong key={index} className="font-semibold">
            {renderInline(node.children)}
          </strong>
        );
      case "em":
        return <em key={index}>{renderInline(node.children)}</em>;
    }
  });
}

function renderLines(lines: Line[]): ReactNode {
  return lines.map((line, index) => (
    <Fragment key={index}>
      {index > 0 && <br />}
      {renderInline(line)}
    </Fragment>
  ));
}

function renderList(list: ListBlock, key?: number): ReactNode {
  const items = list.items.map((item, index) => (
    <li key={index}>
      {renderLines(item.lines)}
      {item.children.map((child, childIndex) => renderList(child, childIndex))}
    </li>
  ));
  return list.ordered ? (
    <ol
      key={key}
      start={list.start === 1 ? undefined : list.start}
      className="flex list-decimal flex-col gap-1 pl-6"
    >
      {items}
    </ol>
  ) : (
    <ul key={key} className="flex list-disc flex-col gap-1 pl-6">
      {items}
    </ul>
  );
}

function renderBlock(block: Block, index: number): ReactNode {
  switch (block.type) {
    case "heading":
      return (
        <p key={index} className="font-semibold">
          {renderInline(block.line)}
        </p>
      );
    case "paragraph":
      return <p key={index}>{renderLines(block.lines)}</p>;
    case "list":
      return renderList(block, index);
  }
}

/**
 * Texto del modelo con un subconjunto seguro de Markdown (ver `parseMarkdown.ts`). Se arma con
 * elementos de React: nada se interpreta como HTML.
 */
export function Markdown({ text, className }: { text: string; className?: string }) {
  const blocks = useMemo(() => parseMarkdown(text), [text]);
  return (
    <div className={cn("flex flex-col gap-2 break-words", className)}>{blocks.map(renderBlock)}</div>
  );
}
