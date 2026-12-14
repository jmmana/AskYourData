import {
  Bot,
  CheckCircle2,
  CircleDashed,
  Loader2,
  Pencil,
  Plug,
  Plus,
  Search,
  Star,
  Trash2,
  XCircle,
} from "lucide-react";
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
import type { CatalogEntry, ProbeResult, Provider } from "./api";
import { fallbackIndex, formatLatency, taskLabel } from "./catalog";
import { ProviderBrandIcon } from "./ProviderBrandIcon";
import { TestResultView } from "./TestResultView";

interface ConnectedProvidersTableProps {
  providers: Provider[];
  catalog: CatalogEntry[];
  results: Record<string, ProbeResult>;
  testingId: string | null;
  deletingId: string | null;
  isAdmin: boolean;
  onTest: (id: string) => void;
  onEdit: (provider: Provider) => void;
  onDelete: (id: string) => void;
  onStartWizard: () => void;
}

export function ConnectedProvidersTable({
  providers,
  catalog,
  results,
  testingId,
  deletingId,
  isAdmin,
  onTest,
  onEdit,
  onDelete,
  onStartWizard,
}: ConnectedProvidersTableProps) {
  const { t } = useI18n();
  const [search, setSearch] = useState("");
  const [confirmDelete, setConfirmDelete] = useState<Provider | null>(null);

  const kindLabels = useMemo(
    () => new Map(catalog.map((c) => [c.kind, c.label])),
    [catalog],
  );

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return providers;
    return providers.filter(
      (p) =>
        p.name.toLowerCase().includes(q) ||
        p.model.toLowerCase().includes(q) ||
        (kindLabels.get(p.kind) ?? p.kind).toLowerCase().includes(q),
    );
  }, [providers, search, kindLabels]);

  return (
    <section
      aria-labelledby="configured-title"
      className="overflow-hidden rounded-xl border bg-card text-card-foreground shadow-2xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b px-5 py-4">
        <div className="grid gap-0.5">
          <div className="flex items-center gap-2">
            <h2 id="configured-title" className="text-base font-semibold tracking-tight">
              {t("providers.configured")}
            </h2>
            <span className="font-mono text-xs tabular-nums text-muted-foreground">
              · {providers.length}
            </span>
          </div>
          <p className="text-xs text-muted-foreground">{t("providers.configuredDesc")}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {providers.length > 2 && (
            <div className="relative w-56">
              <Search
                aria-hidden
                className="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground"
              />
              <Input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filtrar conectados…"
                aria-label="Filtrar proveedores conectados"
                className="h-8 pl-8 text-xs"
              />
            </div>
          )}
          {isAdmin && (
            <Button size="sm" variant="outline" onClick={onStartWizard}>
              <Plus className="size-3.5" aria-hidden />
              {t("providers.add")}
            </Button>
          )}
        </div>
      </div>

      {providers.length === 0 ? (
        <div className="flex flex-col items-center gap-3 px-6 py-12 text-center">
          <div className="flex size-10 items-center justify-center rounded-xl border bg-muted/50 text-muted-foreground">
            <Bot className="size-5" aria-hidden />
          </div>
          <div className="grid gap-1">
            <p className="text-sm font-medium">{t("providers.empty")}</p>
            <p className="text-xs text-muted-foreground">
              Usa el asistente de configuración arriba para conectar tu primer modelo de IA.
            </p>
          </div>
          {isAdmin && (
            <Button size="sm" onClick={onStartWizard}>
              <Plus className="size-3.5" aria-hidden />
              {t("providers.add")}
            </Button>
          )}
        </div>
      ) : filtered.length === 0 ? (
        <div className="px-6 py-10 text-center text-sm text-muted-foreground">
          Ningún proveedor coincide con «{search}».
        </div>
      ) : (
        <div className="overflow-x-auto">
          <Table className="w-full border-collapse text-left text-sm">
            <TableHeader>
              <TableRow className="border-b bg-muted/35 text-xs font-medium text-muted-foreground">
                <TableHead className="px-5 py-2.5">{t("providers.colProvider")}</TableHead>
                <TableHead className="px-4 py-2.5">{t("providers.colModel")}</TableHead>
                <TableHead className="px-4 py-2.5">{t("providers.colTasks")}</TableHead>
                <TableHead className="px-4 py-2.5">{t("providers.colStatus")}</TableHead>
                {isAdmin && (
                  <TableHead className="px-5 py-2.5 text-right">{t("providers.colActions")}</TableHead>
                )}
              </TableRow>
            </TableHeader>
            <TableBody className="divide-y">
              {filtered.map((p) => {
                const result = results[p.id];
                const isTesting = testingId === p.id;
                const isDeleting = deletingId === p.id;
                const fb = fallbackIndex(p);
                const kindLabel = kindLabels.get(p.kind) ?? (p.kind === "fake" ? "Simulado" : p.kind);

                const taskItems = p.tasks.map((task) => taskLabel(task));
                if (fb !== null) taskItems.push(t("providers.fallback", { index: fb + 1 }));

                return (
                  <TableRow
                    key={p.id}
                    aria-label={p.name}
                    className="group transition-colors hover:bg-muted/25"
                  >
                    <TableCell className="px-5 py-3 align-middle">
                      <div className="flex items-center gap-3">
                        <ProviderBrandIcon kind={p.kind} className="size-9" />
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-medium text-foreground">{p.name}</span>
                            {p.is_default && (
                              <span className="inline-flex items-center gap-1 text-xs font-medium text-amber-600 dark:text-amber-400">
                                <Star
                                  className="size-3.5 fill-current"
                                  role="img"
                                  aria-label={t("providers.default")}
                                />
                                <span>{t("providers.default")}</span>
                              </span>
                            )}
                          </div>
                          <div className="flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
                            <span>{kindLabel}</span>
                            {p.managed_by === "config" && (
                              <>
                                <span aria-hidden>·</span>
                                <span>{t("providers.managedByConfig")}</span>
                              </>
                            )}
                          </div>
                        </div>
                      </div>
                    </TableCell>

                    <TableCell className="px-4 py-3 align-middle">
                      <span className="font-mono text-xs text-foreground">{p.model}</span>
                    </TableCell>

                    <TableCell className="px-4 py-3 align-middle">
                      {taskItems.length > 0 ? (
                        <span className="text-xs text-foreground">{taskItems.join(" · ")}</span>
                      ) : (
                        <span className="text-xs text-muted-foreground">
                          {t("providers.noTasks")}
                        </span>
                      )}
                    </TableCell>

                    <TableCell className="px-4 py-3 align-middle">
                      <div className="grid gap-1">
                        {isTesting ? (
                          <span className="inline-flex items-center gap-1.5 text-xs font-medium text-indigo-600 dark:text-indigo-300">
                            <Loader2 className="size-3.5 animate-spin motion-reduce:animate-none" aria-hidden />
                            {t("providers.testing")}
                          </span>
                        ) : !result ? (
                          <span className="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
                            <CircleDashed className="size-3.5" aria-hidden />
                            {t("providers.untested")}
                          </span>
                        ) : result.ok ? (
                          <span className="inline-flex items-center gap-1.5 text-xs font-medium tabular-nums text-emerald-700 dark:text-emerald-400">
                            <CheckCircle2 className="size-3.5" aria-hidden />
                            {t("providers.connected", { latency: formatLatency(result.latency_ms) })}
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1.5 text-xs font-medium text-destructive">
                            <XCircle className="size-3.5" aria-hidden />
                            {t("providers.withError")}
                          </span>
                        )}
                        {result && !result.ok && (
                          <div className="max-w-xs">
                            <TestResultView result={result} />
                          </div>
                        )}
                      </div>
                    </TableCell>

                    {isAdmin && (
                      <TableCell className="px-5 py-3 text-right align-middle">
                        <div className="inline-flex items-center justify-end gap-1.5">
                          <Button
                            variant="outline"
                            size="sm"
                            disabled={isTesting}
                            onClick={() => onTest(p.id)}
                            aria-label={`Probar conexión de ${p.name}`}
                            className="h-8 whitespace-nowrap px-2.5 text-xs"
                          >
                            <Plug className="size-3.5" aria-hidden />
                            {isTesting ? t("providers.testing") : t("providers.testConnection")}
                          </Button>
                          {p.managed_by !== "config" && (
                            <>
                              <Button
                                variant="ghost"
                                size="sm"
                                onClick={() => onEdit(p)}
                                aria-label={`Editar ${p.name}`}
                                className="h-8 whitespace-nowrap px-2.5 text-xs"
                              >
                                <Pencil className="size-3.5" aria-hidden />
                                {t("providers.edit")}
                              </Button>
                              <Button
                                variant="ghost"
                                size="sm"
                                disabled={isDeleting}
                                onClick={() => setConfirmDelete(p)}
                                aria-label={`Eliminar ${p.name}`}
                                className="h-8 px-2 text-muted-foreground hover:text-destructive"
                              >
                                <Trash2 className="size-3.5" aria-hidden />
                              </Button>
                            </>
                          )}
                        </div>
                      </TableCell>
                    )}
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        </div>
      )}

      {confirmDelete && (
        <Dialog open onOpenChange={(open) => !open && setConfirmDelete(null)}>
          <DialogContent className="max-w-md">
            <DialogHeader>
              <DialogTitle>{t("providers.deleteTitle")}</DialogTitle>
              <DialogDescription>
                {t("providers.deleteDesc", { name: confirmDelete.name })}
              </DialogDescription>
            </DialogHeader>
            <div className="mt-2 flex justify-end gap-2">
              <Button variant="outline" onClick={() => setConfirmDelete(null)}>
                Cancelar
              </Button>
              <Button
                variant="destructive"
                disabled={deletingId === confirmDelete.id}
                onClick={() => {
                  const id = confirmDelete.id;
                  setConfirmDelete(null);
                  onDelete(id);
                }}
              >
                {t("providers.delete")}
              </Button>
            </div>
          </DialogContent>
        </Dialog>
      )}
    </section>
  );
}
