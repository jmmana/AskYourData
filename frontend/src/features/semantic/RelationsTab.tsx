import { GitFork, Maximize2, Minimize2, Plus, Trash2 } from "lucide-react";
import { useState } from "react";
import { SchemaFlowDiagram } from "@/components/SchemaFlowDiagram";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { useI18n } from "@/lib/i18n";
import { describedBy, type FieldErrors } from "./errors";
import { FieldError } from "./FieldError";
import { selectClass } from "./styles";
import type { SemanticModel } from "./types";
import { SelectField } from "@/components/ui/select-field";

interface Props {
  model: SemanticModel;
  errors: FieldErrors;
  datasourceId?: string;
  onChange: (model: SemanticModel) => void;
}

function RefSelect({
  label,
  value,
  model,
  describedById,
  onChange,
}: {
  label: string;
  value: string;
  model: SemanticModel;
  describedById?: string;
  onChange: (value: string) => void;
}) {
  const tables = model.tables ?? [];
  const known = tables.some((t) => (t.columns ?? []).some((c) => `${t.name}.${c.name}` === value));
  return (
    <SelectField
      aria-label={label}
      aria-describedby={describedById}
      className={selectClass}
      value={value}
      onChange={(event) => onChange(event.target.value)}
    >
      <option value="">Elige tabla.columna…</option>
      {value !== "" && !known && <option value={value}>{value}</option>}
      {tables.map((table) => (
        <optgroup key={table.name} label={table.name}>
          {(table.columns ?? []).map((column) => (
            <option key={column.name} value={`${table.name}.${column.name}`}>
              {table.name}.{column.name}
            </option>
          ))}
        </optgroup>
      ))}
    </SelectField>
  );
}

export function RelationsTab({ model, errors, datasourceId, onChange }: Props) {
  const { t } = useI18n();
  const relationships = model.relationships ?? [];
  const tables = model.tables ?? [];
  const [diagramOpen, setDiagramOpen] = useState(false);
  const [diagramFullscreen, setDiagramFullscreen] = useState(false);

  function update(next: typeof relationships) {
    onChange({ ...model, relationships: next });
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm text-muted-foreground">
          Cada relación une una columna con otra (por ejemplo, <code>facturas.cliente_id</code> con{" "}
          <code>clientes.id</code>) para que AskYourData sepa cómo cruzar las tablas.
        </p>
        {tables.length > 0 && (
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => setDiagramOpen(true)}
            className="gap-1.5 whitespace-nowrap shrink-0"
          >
            <GitFork className="size-3.5" aria-hidden />
            <span>{t("chat.diagramViewButton")}</span>
          </Button>
        )}
      </div>
      {relationships.length === 0 && (
        <p className="text-sm text-muted-foreground">Todavía no hay relaciones.</p>
      )}
      <ul aria-label="Relaciones" className="flex flex-col gap-3">
        {relationships.map((relation, i) => (
          <li key={i} className="grid items-start gap-2 md:grid-cols-[1fr_1fr_auto]">
            <div className="flex flex-col gap-1">
              <RefSelect
                label={`Desde, relación ${i + 1}`}
                value={relation.from}
                model={model}
                describedById={describedBy(errors, `relationships[${i}].from`)}
                onChange={(from) =>
                  update(relationships.map((r, j) => (j === i ? { ...r, from } : r)))
                }
              />
              <FieldError errors={errors} path={`relationships[${i}].from`} />
            </div>
            <div className="flex flex-col gap-1">
              <RefSelect
                label={`Hacia, relación ${i + 1}`}
                value={relation.to}
                model={model}
                describedById={describedBy(errors, `relationships[${i}].to`)}
                onChange={(to) => update(relationships.map((r, j) => (j === i ? { ...r, to } : r)))}
              />
              <FieldError errors={errors} path={`relationships[${i}].to`} />
            </div>
            <Button
              type="button"
              variant="ghost"
              size="icon"
              aria-label={`Quitar relación ${i + 1}`}
              onClick={() => update(relationships.filter((_, j) => j !== i))}
            >
              <Trash2 aria-hidden />
            </Button>
          </li>
        ))}
      </ul>
      <div>
        <Button
          type="button"
          variant="outline"
          onClick={() => update([...relationships, { from: "", to: "" }])}
        >
          <Plus aria-hidden /> Agregar relación
        </Button>
      </div>

      <Dialog
        open={diagramOpen}
        onOpenChange={(open) => {
          setDiagramOpen(open);
          if (!open) setDiagramFullscreen(false);
        }}
      >
        <DialogContent
          className={
            diagramFullscreen
              ? "left-0 top-0 flex h-dvh w-screen max-w-none translate-x-0 translate-y-0 flex-col gap-0 overflow-hidden rounded-none border-0 p-0"
              : "flex h-[90vh] w-[96vw] max-w-[1640px] flex-col gap-0 overflow-hidden p-0"
          }
        >
          <div className="flex shrink-0 items-center justify-between gap-4 border-b bg-card px-5 py-3 pr-12">
            <DialogHeader className="min-w-0 gap-0.5">
              <div className="flex flex-wrap items-center gap-2.5">
                <GitFork className="size-4 shrink-0 text-[#4F46E5] dark:text-cyan-400" aria-hidden />
                <DialogTitle className="text-base">{t("chat.diagramTitle")}</DialogTitle>
                <span className="text-xs text-muted-foreground">
                  · {t("chat.diagramStats", { tables: tables.length, relations: relationships.length })}
                </span>
              </div>
              <DialogDescription className="truncate text-xs">
                {t("chat.diagramDesc")}
              </DialogDescription>
            </DialogHeader>
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => setDiagramFullscreen((prev) => !prev)}
              className="h-8 gap-1.5 whitespace-nowrap shrink-0"
            >
              {diagramFullscreen ? (
                <>
                  <Minimize2 className="size-3.5" aria-hidden />
                  <span>{t("chat.diagramExitFullscreen")}</span>
                </>
              ) : (
                <>
                  <Maximize2 className="size-3.5" aria-hidden />
                  <span>{t("chat.diagramFullscreen")}</span>
                </>
              )}
            </Button>
          </div>
          <div className="min-h-0 flex-1 overflow-hidden bg-background">
            <SchemaFlowDiagram
              tables={tables}
              relationships={relationships}
              storageKey={datasourceId ?? (model.name || undefined)}
              onTableColorChange={(tableName, colorId) =>
                onChange({
                  ...model,
                  tables: tables.map((tbl) =>
                    tbl.name === tableName ? { ...tbl, color: colorId } : tbl,
                  ),
                })
              }
              onSaveTableAnnotations={(payload) =>
                onChange({
                  ...model,
                  tables: tables.map((tbl) => {
                    if (tbl.name !== payload.tableName) return tbl;
                    const nextCols = payload.columnComments
                      ? (tbl.columns ?? []).map((col) =>
                          Object.prototype.hasOwnProperty.call(payload.columnComments!, col.name)
                            ? { ...col, description: payload.columnComments![col.name] }
                            : col,
                        )
                      : tbl.columns;
                    return {
                      ...tbl,
                      ...(payload.description !== undefined
                        ? { description: payload.description }
                        : {}),
                      ...(payload.color !== undefined ? { color: payload.color } : {}),
                      columns: nextCols,
                    };
                  }),
                })
              }
            />
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}
