import { ArrowDown, ArrowUp, ChevronsUpDown } from "lucide-react";
import { useMemo, useState } from "react";
import type { ResultData } from "../types";
import { formatCell } from "./format";
import type { FormatOptions } from "./format";
import { isNumericColumn } from "./shape";
import { sortRows } from "./sort";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";

interface Sort {
  index: number;
  dir: "asc" | "desc";
}

export function ResultTable({
  result,
  locale,
  onOpenGrid,
  rowHint,
}: {
  result: ResultData;
  onOpenGrid?: () => void;
  rowHint?: string;
} & FormatOptions) {
  const [sort, setSort] = useState<Sort | null>(null);
  const numeric = useMemo(() => result.columns.map((_, i) => isNumericColumn(result, i)), [result]);
  const rows = useMemo(
    () => (sort ? sortRows(result.rows, sort.index, sort.dir) : result.rows),
    [result.rows, sort],
  );

  function toggle(index: number) {
    setSort((current) =>
      current?.index !== index
        ? { index, dir: "asc" }
        : current.dir === "asc"
          ? { index, dir: "desc" }
          : null,
    );
  }

  return (
    <div className="overflow-hidden rounded-md border">
      <div className="max-h-96 overflow-auto">
        <Table className="w-full text-sm">
          <TableHeader className="sticky top-0 bg-muted">
            <TableRow>
              {result.columns.map((name, i) => {
                const active = sort?.index === i ? sort.dir : null;
                const Icon =
                  active === "asc" ? ArrowUp : active === "desc" ? ArrowDown : ChevronsUpDown;
                return (
                  <TableHead
                    key={i}
                    scope="col"
                    aria-sort={
                      active === "asc" ? "ascending" : active === "desc" ? "descending" : "none"
                    }
                    className={`px-3 py-2 font-medium ${numeric[i] ? "text-right" : "text-left"}`}
                  >
                    <button
                      type="button"
                      onClick={(event) => {
                        event.stopPropagation();
                        toggle(i);
                      }}
                      className={`inline-flex items-center gap-1 ${numeric[i] ? "flex-row-reverse" : ""}`}
                    >
                      {name}
                      <Icon aria-hidden className="size-3.5" />
                    </button>
                  </TableHead>
                );
              })}
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((row, r) => (
              <TableRow
                key={r}
                onClick={onOpenGrid}
                className={`border-t ${onOpenGrid ? "cursor-pointer transition-colors hover:bg-muted/50" : ""}`}
              >
                {result.columns.map((_, c) => (
                  <TableCell
                    key={c}
                    className={`px-3 py-1.5 ${numeric[c] ? "text-right tabular-nums" : "text-left"}`}
                  >
                    {formatCell(row[c], { locale })}
                  </TableCell>
                ))}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
      {onOpenGrid && rowHint && (
        <button
          type="button"
          onClick={onOpenGrid}
          className="flex w-full items-center justify-center border-t bg-muted/30 px-3 py-1.5 text-xs text-muted-foreground transition-colors hover:bg-muted/60 hover:text-foreground"
        >
          {rowHint}
        </button>
      )}
    </div>
  );
}
