import { ArrowDown, ArrowUp, ChevronsUpDown, Download, Search, Table2 } from "lucide-react";
import { useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { useI18n } from "@/lib/i18n";
import type { ResultData } from "../types";
import { downloadCsv } from "./csv";
import { formatCell } from "./format";
import { isNumericColumn } from "./shape";
import { sortRows } from "./sort";

interface DataGridModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  result: ResultData;
  locale: string;
  initialTab?: "summary" | "detail";
}

interface SortState {
  index: number;
  dir: "asc" | "desc";
}

export function DataGridModal({
  open,
  onOpenChange,
  result,
  locale,
  initialTab = "summary",
}: DataGridModalProps) {
  const { t } = useI18n();
  const hasDetail = Boolean(
    result.detail_columns &&
      result.detail_columns.length > 0 &&
      result.detail_rows &&
      result.detail_rows.length > 0,
  );
  const [tab, setTab] = useState<"summary" | "detail">(
    initialTab === "detail" && hasDetail ? "detail" : "summary",
  );
  const [search, setSearch] = useState("");
  const [sort, setSort] = useState<SortState | null>(null);

  const activeTab = tab === "detail" && hasDetail ? "detail" : "summary";
  const activeColumns =
    activeTab === "detail" ? (result.detail_columns ?? result.columns) : result.columns;
  const activeRows =
    activeTab === "detail" ? (result.detail_rows ?? result.rows) : result.rows;
  const totalCount =
    activeTab === "detail"
      ? (result.detail_row_count ?? activeRows.length)
      : activeRows.length;

  const activeResult: ResultData = useMemo(
    () => ({
      columns: activeColumns,
      rows: activeRows,
      row_count: activeRows.length,
      truncated: false,
      elapsed_ms: result.elapsed_ms,
    }),
    [activeColumns, activeRows, result.elapsed_ms],
  );

  const numeric = useMemo(
    () => activeColumns.map((_, i) => isNumericColumn(activeResult, i)),
    [activeColumns, activeResult],
  );

  const filteredAndSorted = useMemo(() => {
    const q = search.trim().toLowerCase();
    const filtered = q
      ? activeRows.filter((row) =>
          row.some((cell) =>
            cell !== null && cell !== undefined && String(cell).toLowerCase().includes(q),
          ),
        )
      : activeRows;
    return sort ? sortRows(filtered, sort.index, sort.dir) : filtered;
  }, [activeRows, search, sort]);

  function toggleSort(index: number) {
    setSort((current) =>
      current?.index !== index
        ? { index, dir: "asc" }
        : current.dir === "asc"
          ? { index, dir: "desc" }
          : null,
    );
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="flex h-[88vh] w-[96vw] max-w-6xl flex-col gap-0 overflow-hidden p-0">
        <div className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-b bg-card px-5 py-3.5 pr-12">
          <DialogHeader className="min-w-0 gap-0.5">
            <div className="flex items-center gap-2">
              <Table2 className="size-4 shrink-0 text-[#4F46E5] dark:text-cyan-400" aria-hidden />
              <DialogTitle className="text-base">{t("chat.gridTitle")}</DialogTitle>
            </div>
            <DialogDescription className="text-xs">{t("chat.gridDesc")}</DialogDescription>
          </DialogHeader>

          <Button
            type="button"
            size="sm"
            variant="outline"
            onClick={() =>
              downloadCsv(
                { ...activeResult, rows: filteredAndSorted, row_count: filteredAndSorted.length },
                activeTab === "detail" ? "detalle-datos.csv" : "resumen-datos.csv",
              )
            }
          >
            <Download className="size-4" aria-hidden />
            {t("chat.exportCsv")}
          </Button>
        </div>

        <div className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-b bg-muted/25 px-5 py-2.5">
          <div className="flex flex-wrap items-center gap-2">
            {hasDetail && (
              <div className="flex items-center gap-1 rounded-lg border bg-card p-0.5">
                <button
                  type="button"
                  onClick={() => {
                    setTab("summary");
                    setSort(null);
                  }}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                    activeTab === "summary"
                      ? "bg-[#4F46E5] text-white"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  {t("chat.gridTabSummary", { count: result.rows.length })}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setTab("detail");
                    setSort(null);
                  }}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                    activeTab === "detail"
                      ? "bg-[#4F46E5] text-white"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  {t("chat.gridTabDetail", { count: result.detail_rows?.length ?? 0 })}
                </button>
              </div>
            )}

            <span className="text-xs text-muted-foreground">
              {t("chat.gridRowsShown", {
                shown: new Intl.NumberFormat(locale).format(filteredAndSorted.length),
                total: new Intl.NumberFormat(locale).format(totalCount),
              })}
            </span>
          </div>

          <div className="relative w-full sm:w-72">
            <Search
              className="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground"
              aria-hidden
            />
            <Input
              type="search"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder={t("chat.gridSearch")}
              aria-label={t("chat.gridSearch")}
              className="h-8 pl-8 text-xs"
            />
          </div>
        </div>

        <div className="min-h-0 flex-1 overflow-auto bg-background">
          <Table className="w-full text-sm">
            <TableHeader className="sticky top-0 z-10 bg-muted shadow-2xs">
              <TableRow>
                <TableHead className="w-12 px-3 py-2 text-right font-mono text-xs text-muted-foreground">
                  #
                </TableHead>
                {activeColumns.map((name, i) => {
                  const active = sort?.index === i ? sort.dir : null;
                  const Icon =
                    active === "asc" ? ArrowUp : active === "desc" ? ArrowDown : ChevronsUpDown;
                  return (
                    <TableHead
                      key={`${name}-${i}`}
                      scope="col"
                      aria-sort={
                        active === "asc" ? "ascending" : active === "desc" ? "descending" : "none"
                      }
                      className={`px-3 py-2 font-medium whitespace-nowrap ${
                        numeric[i] ? "text-right" : "text-left"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => toggleSort(i)}
                        className={`inline-flex items-center gap-1 ${
                          numeric[i] ? "flex-row-reverse" : ""
                        }`}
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
              {filteredAndSorted.length === 0 ? (
                <TableRow>
                  <TableCell
                    colSpan={activeColumns.length + 1}
                    className="py-10 text-center text-sm text-muted-foreground"
                  >
                    {t("chat.noRows")}
                  </TableCell>
                </TableRow>
              ) : (
                filteredAndSorted.map((row, r) => (
                  <TableRow key={r} className="border-t hover:bg-muted/40">
                    <TableCell className="px-3 py-1.5 text-right font-mono text-xs text-muted-foreground">
                      {r + 1}
                    </TableCell>
                    {activeColumns.map((_, c) => (
                      <TableCell
                        key={c}
                        className={`px-3 py-1.5 whitespace-nowrap ${
                          numeric[c] ? "text-right tabular-nums" : "text-left"
                        }`}
                      >
                        {formatCell(row[c], { locale })}
                      </TableCell>
                    ))}
                  </TableRow>
                ))
              )}
            </TableBody>
          </Table>
        </div>
      </DialogContent>
    </Dialog>
  );
}
