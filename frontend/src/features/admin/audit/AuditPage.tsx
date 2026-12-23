import { useMutation, useQuery } from "@tanstack/react-query";
import { AlertTriangle, Check, Download, History, ScrollText, ShieldAlert } from "lucide-react";
import { useState, type ReactNode } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { listDatasources } from "@/features/datasources/api";
import { listApiKeys } from "@/features/integrations/api";
import {
  PAGE_SIZE,
  emptyFilters,
  exportAudit,
  getPrompts,
  listAudit,
  type AuditEntry,
  type AuditFilters,
  type AuditPrompt,
  type AuditStatus,
} from "./api";
import { RetentionDialog } from "./RetentionDialog";
import { Alert } from "@/components/ui/alert";
import { SelectField } from "@/components/ui/select-field";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useI18n } from "@/lib/i18n";

const none = "—";
const STATUS_LABELS: Record<AuditStatus, string> = {
  ok: "Completado",
  rejected: "Rechazado",
  error: "Error",
};
/** Por qué se rechazó; los demás códigos son técnicos y salen tal cual. */
const REASON_LABELS: Record<string, string> = {
  write_request: "Pidió cambiar datos",
  hidden_data: "Pidió un dato oculto",
  out_of_scope: "Ajeno a los datos",
};
const RATING_LABELS = { up: "👍 Correcta", down: "👎 Incorrecta" };
const selectClass =
  "flex h-9 w-full rounded-md border border-input bg-card px-3 py-1 text-sm disabled:opacity-50";

const dateTime = (value: string) => new Date(value).toLocaleString("es");
const text = (value: string | number | null | undefined) =>
  value === null || value === undefined || value === "" ? none : String(value);

function who(entry: AuditEntry): string {
  if (entry.external_user_id) return `${entry.external_user_id} (vía ${text(entry.api_key_name)})`;
  return entry.user_email ?? none;
}

function errorText(error: unknown): string | null {
  return error instanceof Error ? error.message : null;
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="grid gap-1 text-xs font-medium text-muted-foreground">
      {label}
      {children}
    </label>
  );
}

/** Los rechazos de antes de la 1.3.0 se guardaron como `ok`, sin motivo; su plan sí lo dice. */
const shownStatus = (entry: AuditEntry): AuditStatus =>
  entry.status === "ok" && entry.plan?.intent === "out_of_scope" ? "rejected" : entry.status;

const reason = (entry: AuditEntry) =>
  entry.error_code ? (REASON_LABELS[entry.error_code] ?? entry.error_code) : null;

function StatusBadge({ entry }: { entry: AuditEntry }) {
  const status = shownStatus(entry);
  // Verde: respondió. Amarillo: ajeno a los datos, o sin motivo guardado. Rojo: hay que revisarlo.
  const [variant, Icon] =
    status === "ok"
      ? (["success", Check] as const)
      : entry.error_code === "out_of_scope" || status !== entry.status
        ? (["warning", AlertTriangle] as const)
        : (["destructive", ShieldAlert] as const);
  return (
    <Badge variant={variant} className="gap-1" title={reason(entry) ?? undefined}>
      <Icon className="size-3" aria-hidden />
      {STATUS_LABELS[status]}
    </Badge>
  );
}

function Detail({ label, value }: { label: string; value: string }) {
  return (
    <div className="grid gap-0.5">
      <dt className="text-xs font-medium text-muted-foreground">{label}</dt>
      <dd className="text-sm">{value}</dd>
    </div>
  );
}

function Code({ title, code }: { title: string; code: string | null }) {
  return (
    <div className="grid min-w-0 gap-1">
      <h3 className="text-sm font-medium">{title}</h3>
      <pre className="overflow-x-auto whitespace-pre-wrap rounded-md bg-muted p-3 font-mono text-xs [overflow-wrap:anywhere]">
        {code ?? none}
      </pre>
    </div>
  );
}

const TABS = [
  ["summary", "Resumen"],
  ["sql", "SQL"],
  ["plan", "Plan"],
  ["usage", "Uso de IA"],
  ["prompts", "Enviado a la IA"],
] as const;
const tabClass =
  "min-h-0 flex-1 content-start gap-4 overflow-y-auto pt-2 pr-1 data-[state=active]:grid";

const TASK_LABELS: Record<string, string> = {
  planner: "Entender la pregunta",
  sql: "Corregir el SQL",
  answer: "Redactar la respuesta",
  analysis: "Analizar el resultado",
};
const ROLE_LABELS: Record<string, string> = { system: "Instrucciones", user: "Mensaje" };

/** Dos columnas: el modelo semántico, que es lo que más se busca, y lo que lo rodea. */
function columns(messages: AuditPrompt["messages"]) {
  const all = messages.flatMap((message) => {
    const title = ROLE_LABELS[message.role] ?? message.role;
    const found = /^<modelo_semantico>\n[^]*?^<\/modelo_semantico>/m.exec(message.content);
    if (!found) return [{ title, code: message.content, model: false }];
    const after = message.content.slice(found.index + found[0].length);
    return [
      { title, code: message.content.slice(0, found.index), model: false },
      { title: "Modelo semántico (tablas, columnas y métricas)", code: found[0], model: true },
      { title: "Después del modelo", code: after, model: false },
    ];
  });
  const blocks = all.filter((block) => block.code.trim());
  const model = blocks.filter((block) => block.model);
  // Sin modelo (redactar, analizar), el mensaje va primero: las instrucciones son siempre iguales.
  return model.length > 0
    ? [model, blocks.filter((block) => !block.model)]
    : [blocks.slice(1), blocks.slice(0, 1)];
}

/** Se pide al abrir la pestaña: el modelo semántico completo pesa. */
function Prompts({ id }: { id: string }) {
  const prompts = useQuery({ queryKey: ["audit-prompts", id], queryFn: () => getPrompts(id) });
  if (prompts.isError) {
    return (
      <Alert variant="error" className="text-sm">
        {errorText(prompts.error)}
      </Alert>
    );
  }
  const note = prompts.isPending
    ? "Cargando…"
    : prompts.data === null
      ? "No hay texto guardado: el turno es anterior a esta función o ya cumplió el plazo de retención."
      : prompts.data.length === 0
        ? "Este turno no usó la IA."
        : "Esto es lo que recibió la IA. Los datos de tu base no se guardan aquí: donde iban hay un aviso entre corchetes.";
  return (
    <>
      <p className="text-sm text-muted-foreground">{note}</p>
      {prompts.data?.map((prompt, i) => (
        <section key={i} className="grid min-w-0 gap-3">
          <h3 className="text-sm font-semibold">
            {i + 1}. {TASK_LABELS[prompt.task] ?? prompt.task}
          </h3>
          <div className="grid items-start gap-4 lg:grid-cols-2">
            {columns(prompt.messages).map((blocks, j) => (
              <div key={j} className="grid min-w-0 gap-4">
                {blocks.map((block) => (
                  <Code key={block.title} title={block.title} code={block.code.trim()} />
                ))}
              </div>
            ))}
          </div>
        </section>
      ))}
    </>
  );
}

function EntryDialog({ entry, onClose }: { entry: AuditEntry; onClose: () => void }) {
  const filters = entry.filters_applied
    ? Object.entries(entry.filters_applied)
        .flatMap(([kind, items]) => items.map((item) => `${kind}: ${item}`))
        .join("\n")
    : "";
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      {/* Alto fijo y dentro de la ventana: lo largo se desplaza en su pestaña. */}
      <DialogContent className="flex h-[90dvh] w-[calc(100vw-2rem)] max-w-7xl flex-col">
        <DialogHeader>
          <DialogTitle>Detalle del turno</DialogTitle>
          <DialogDescription>{dateTime(entry.created_at)}</DialogDescription>
        </DialogHeader>
        <Tabs defaultValue="summary" className="flex min-h-0 flex-1 flex-col">
          <TabsList className="h-auto flex-wrap justify-start self-start">
            {TABS.map(([value, label]) => (
              <TabsTrigger key={value} value={value} className="px-2.5 sm:px-3">
                {label}
              </TabsTrigger>
            ))}
          </TabsList>
          <TabsContent value="summary" className={tabClass}>
            <Code title="Pregunta" code={entry.question} />
            <dl className="grid grid-cols-2 gap-3 lg:grid-cols-4">
              <Detail label="Resultado" value={STATUS_LABELS[shownStatus(entry)]} />
              <Detail label="Motivo" value={text(reason(entry))} />
              <Detail label="Usuario" value={text(entry.user_email)} />
              <Detail label="Usuario final" value={text(entry.external_user_id)} />
              <Detail label="Rol" value={text(entry.role)} />
              <Detail label="API key" value={text(entry.api_key_name)} />
              <Detail label="Fuente" value={text(entry.datasource)} />
              <Detail label="Filas devueltas" value={text(entry.row_count)} />
              <Detail
                label="Valoración"
                value={entry.rating ? RATING_LABELS[entry.rating] : none}
              />
            </dl>
            {entry.rating_comment && (
              <Code title="Comentario de quien preguntó" code={entry.rating_comment} />
            )}
          </TabsContent>
          <TabsContent value="sql" className={tabClass}>
            <div className="grid items-start gap-4 lg:grid-cols-2">
              <Code title="SQL final" code={entry.sql_final} />
              <Code title="SQL candidato" code={entry.sql_candidate} />
            </div>
            <Code title="Filtros aplicados" code={filters || null} />
          </TabsContent>
          <TabsContent value="plan" className={tabClass}>
            <Code title="Plan" code={entry.plan ? JSON.stringify(entry.plan, null, 2) : null} />
          </TabsContent>
          <TabsContent value="usage" className={tabClass}>
            <dl className="grid grid-cols-2 gap-3 lg:grid-cols-4">
              <Detail label="Proveedor" value={text(entry.provider_kind)} />
              <Detail label="Modelo" value={text(entry.model)} />
              <Detail
                label="Tokens (entrada / salida)"
                value={`${text(entry.tokens_in)} / ${text(entry.tokens_out)}`}
              />
              <Detail
                label="Costo"
                value={entry.cost_usd === null ? none : `US$ ${Number(entry.cost_usd).toFixed(4)}`}
              />
              <Detail
                label="Duración"
                value={entry.elapsed_ms === null ? none : `${entry.elapsed_ms} ms`}
              />
              <Detail label="Versión del modelo semántico" value={text(entry.semantic_version)} />
              <Detail label="Origen del SQL" value={entry.origin === "llm" ? "IA" : "Catálogo"} />
              <Detail label="Tabla resumida" value={text(entry.summary_table)} />
            </dl>
          </TabsContent>
          <TabsContent value="prompts" className={tabClass}>
            <Prompts id={entry.id} />
          </TabsContent>
        </Tabs>
      </DialogContent>
    </Dialog>
  );
}

export function AuditPage() {
  const { t } = useI18n();
  const [draft, setDraft] = useState<AuditFilters>(emptyFilters);
  const [filters, setFilters] = useState<AuditFilters>(emptyFilters);
  const [page, setPage] = useState(1);
  const [selected, setSelected] = useState<AuditEntry | null>(null);
  const [editingRetention, setEditingRetention] = useState(false);

  const audit = useQuery({
    queryKey: ["audit", filters, page],
    queryFn: () => listAudit(filters, page),
  });
  const datasources = useQuery({ queryKey: ["datasources"], queryFn: listDatasources });
  const keys = useQuery({ queryKey: ["api-keys"], queryFn: listApiKeys });

  const download = useMutation({
    mutationFn: async () => {
      const blob = await exportAudit(filters);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "auditoria.csv";
      link.click();
      URL.revokeObjectURL(url);
    },
  });

  const set = (field: keyof AuditFilters) => (value: string) =>
    setDraft((current) => ({ ...current, [field]: value }));
  const total = audit.data?.total ?? 0;
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <section className="mx-auto grid max-w-6xl gap-6">
      <div className="flex items-start justify-between gap-4">
        <div className="grid gap-1">
          <h1 className="flex items-center gap-2 text-2xl font-semibold tracking-tight">
            <ScrollText className="size-6" aria-hidden /> {t("audit.title")}
          </h1>
          <p className="text-muted-foreground">{t("audit.subtitle")}</p>
        </div>
        <div className="flex flex-wrap justify-end gap-2">
          <Button variant="outline" onClick={() => setEditingRetention(true)}>
            <History aria-hidden /> {t("audit.retention")}
          </Button>
          <Button variant="outline" disabled={download.isPending} onClick={() => download.mutate()}>
            <Download aria-hidden /> {t("audit.exportCsv")}
          </Button>
        </div>
      </div>

      <form
        className="grid gap-3 rounded-lg border bg-card p-4 sm:grid-cols-2 lg:grid-cols-4"
        onSubmit={(event) => {
          event.preventDefault();
          setPage(1);
          setFilters(draft);
        }}
      >
        <Field label="Usuario (ID)">
          <Input value={draft.user_id} onChange={(e) => set("user_id")(e.target.value)} />
        </Field>
        <Field label="Usuario final">
          <Input
            value={draft.external_user_id}
            onChange={(e) => set("external_user_id")(e.target.value)}
          />
        </Field>
        <Field label="Fuente">
          <SelectField
            className={selectClass}
            value={draft.datasource_id}
            onChange={(e) => set("datasource_id")(e.target.value)}
          >
            <option value="">Todas</option>
            {datasources.data?.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name}
              </option>
            ))}
          </SelectField>
        </Field>
        <Field label="API key">
          <SelectField
            className={selectClass}
            value={draft.api_key_id}
            onChange={(e) => set("api_key_id")(e.target.value)}
          >
            <option value="">Todas</option>
            {keys.data?.map((k) => (
              <option key={k.id} value={k.id}>
                {k.name}
              </option>
            ))}
          </SelectField>
        </Field>
        <Field label="Estado">
          <SelectField
            className={selectClass}
            value={draft.status}
            onChange={(e) => set("status")(e.target.value)}
          >
            <option value="">Todos</option>
            {(Object.keys(STATUS_LABELS) as AuditStatus[]).map((s) => (
              <option key={s} value={s}>
                {STATUS_LABELS[s]}
              </option>
            ))}
          </SelectField>
        </Field>
        <Field label="Valoración">
          <SelectField
            className={selectClass}
            value={draft.rating}
            onChange={(e) => set("rating")(e.target.value)}
          >
            <option value="">Todas</option>
            <option value="up">{RATING_LABELS.up}</option>
            <option value="down">{RATING_LABELS.down}</option>
          </SelectField>
        </Field>
        <Field label="Desde">
          <Input
            type="date"
            value={draft.date_from}
            onChange={(e) => set("date_from")(e.target.value)}
          />
        </Field>
        <Field label="Hasta">
          <Input
            type="date"
            value={draft.date_to}
            onChange={(e) => set("date_to")(e.target.value)}
          />
        </Field>
        <div className="flex items-end gap-2">
          <Button type="submit">{t("audit.filter")}</Button>
          <Button
            type="button"
            variant="ghost"
            onClick={() => {
              setDraft(emptyFilters);
              setFilters(emptyFilters);
              setPage(1);
            }}
          >
            {t("audit.clear")}
          </Button>
        </div>
      </form>

      {(audit.isError || download.isError) && (
        <Alert variant="error" className="text-sm">
          {errorText(audit.error) ?? errorText(download.error) ?? "No se pudo completar la operación."}
        </Alert>
      )}
      {audit.data?.items.length === 0 && (
        <p className="text-sm text-muted-foreground">{t("audit.empty")}</p>
      )}
      {audit.data && audit.data.items.length > 0 && (
        <div className="overflow-x-auto rounded-lg border bg-card">
          <Table className="w-full text-left text-sm">
            <TableHeader className="border-b text-xs text-muted-foreground">
              <TableRow>
                {["Fecha", "Quién", "Pregunta", "Resultado", "Filas", ""].map((h) => (
                    <TableHead key={h || "acciones"} className="px-3 py-2 font-medium">
                      {h}
                    </TableHead>
                  ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              {audit.data.items.map((entry) => (
                <TableRow key={entry.id} className="border-b whitespace-nowrap last:border-0">
                  <TableCell className="px-3 py-2">{dateTime(entry.created_at)}</TableCell>
                  <TableCell className="px-3 py-2">{who(entry)}</TableCell>
                  <TableCell
                    className="w-full max-w-xs truncate px-3 py-2"
                    title={entry.question ?? undefined}
                  >
                    {text(entry.question)}
                  </TableCell>
                  <TableCell className="px-3 py-2">
                    <StatusBadge entry={entry} />
                    {entry.rating && (
                      <span className="ml-2" title={RATING_LABELS[entry.rating]}>
                        {entry.rating === "up" ? "👍" : "👎"}
                      </span>
                    )}
                  </TableCell>
                  <TableCell className="px-3 py-2">{text(entry.row_count)}</TableCell>
                  <TableCell className="px-3 py-2">
                    <Button
                      variant="ghost"
                      size="sm"
                      aria-label={`Ver detalle de ${text(entry.question)}`}
                      onClick={() => setSelected(entry)}
                    >
                      {t("audit.viewDetail")}
                    </Button>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      )}

      <div className="flex items-center justify-between text-sm text-muted-foreground">
        <span>
          {total} {total === 1 ? "turno" : "turnos"} · página {page} de {pages}
        </span>
        <div className="flex gap-2">
          <Button variant="outline" size="sm" disabled={page <= 1} onClick={() => setPage(page - 1)}>
            {t("audit.previous")}
          </Button>
          <Button
            variant="outline"
            size="sm"
            disabled={page >= pages}
            onClick={() => setPage(page + 1)}
          >
            {t("audit.next")}
          </Button>
        </div>
      </div>

      {editingRetention && <RetentionDialog onClose={() => setEditingRetention(false)} />}
      {selected && <EntryDialog entry={selected} onClose={() => setSelected(null)} />}
    </section>
  );
}
