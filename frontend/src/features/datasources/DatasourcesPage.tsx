import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Database, Pencil, Plus, Plug } from "lucide-react";
import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { useAuth } from "@/features/auth/AuthProvider";
import {
  createDatasource,
  listDatasources,
  retryModel,
  testDatasource,
  updateDatasource,
  type Datasource,
  type DatasourceCreated,
  type DatasourceInput,
  type TestResult,
} from "./api";
import { ERROR_HELP, dialectLabel, privacyLabel } from "./catalog";
import { Alert } from "@/components/ui/alert";
import { useI18n } from "@/lib/i18n";
import { DatasourceForm } from "./DatasourceForm";
import { TestResultView } from "./TestResultView";

type Editing =
  | { mode: "create" }
  | { mode: "edit"; datasource: Datasource }
  /** Creada, pero sin modelo: la base no respondió o no se pudo leer su esquema. */
  | { mode: "notReady"; datasource: Datasource; error: string }
  | null;

type Saved =
  | { created: false; datasource: Datasource }
  | { created: true; datasource: DatasourceCreated };

/** El chat abre con esta fuente elegida (`ChatPage` lee `?fuente=`). */
function chatPath(datasourceId: string): string {
  return `/chat?fuente=${encodeURIComponent(datasourceId)}`;
}

function lastTestText(ds: Datasource, result: TestResult | undefined): string {
  if (result) return result.ok ? "correcta" : "con error";
  if (ds.last_test_ok === null) return "sin probar";
  const when = ds.last_test_at ? ` · ${new Date(ds.last_test_at).toLocaleString("es")}` : "";
  if (ds.last_test_ok) return `correcta${when}`;
  const kind = ds.last_test_error_kind ?? "unknown";
  return `con error (${ERROR_HELP[kind].title})${when}`;
}

export function DatasourcesPage() {
  const { user } = useAuth();
  const { t } = useI18n();
  const isAdmin = user?.is_admin ?? false;
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const [editing, setEditing] = useState<Editing>(null);
  // Detalle de la prueba hecha en esta sesión; el resultado guardado llega con la lista.
  const [results, setResults] = useState<Record<string, TestResult>>({});
  const [testingId, setTestingId] = useState<string | null>(null);

  const query = useQuery({ queryKey: ["datasources"], queryFn: listDatasources });

  const save = useMutation({
    mutationFn: async (input: DatasourceInput): Promise<Saved> =>
      editing?.mode === "edit"
        ? { created: false, datasource: await updateDatasource(editing.datasource.id, input) }
        : { created: true, datasource: await createDatasource(input) },
    onSuccess: async (saved) => {
      await queryClient.invalidateQueries({ queryKey: ["datasources"] });
      if (!saved.created) return setEditing(null);
      const { datasource } = saved;
      // Conectar y usar: con el modelo listo se va directo a preguntar.
      if (datasource.model_ready) {
        setEditing(null);
        navigate(chatPath(datasource.id));
        return;
      }
      setEditing({
        mode: "notReady",
        datasource,
        error: datasource.model_error ?? t("datasources.notReady.fallback"),
      });
    },
  });

  const retry = useMutation({
    mutationFn: (id: string) => retryModel(id),
    onSuccess: (_version, id) => {
      setEditing(null);
      navigate(chatPath(id));
    },
    onError: (error) =>
      setEditing((current) =>
        current?.mode === "notReady" ? { ...current, error: error.message } : current,
      ),
  });

  const test = useMutation({
    mutationFn: (id: string) => testDatasource(id),
    onMutate: (id) => setTestingId(id),
    onSuccess: (result, id) => setResults((current) => ({ ...current, [id]: result })),
    onError: (error, id) =>
      setResults((current) => ({
        ...current,
        [id]: {
          ok: false,
          latency_ms: null,
          server_version: null,
          error: { kind: "unknown", message: error.message },
        },
      })),
    onSettled: async () => {
      setTestingId(null);
      await queryClient.invalidateQueries({ queryKey: ["datasources"] });
    },
  });

  function openEditor(next: Editing) {
    save.reset();
    retry.reset();
    setEditing(next);
  }

  const datasources = query.data ?? [];

  return (
    <section className="mx-auto grid max-w-5xl gap-6">
      <header className="flex items-start justify-between gap-4">
        <div className="grid gap-1">
          <h1 className="text-2xl font-semibold tracking-tight">{t("datasources.title")}</h1>
          <p className="text-muted-foreground">{t("datasources.subtitle")}</p>
        </div>
        {isAdmin && (
          <Button onClick={() => openEditor({ mode: "create" })}>
            <Plus aria-hidden /> {t("datasources.new")}
          </Button>
        )}
      </header>

      {query.isPending && <p className="text-muted-foreground">{t("datasources.loading")}</p>}
      {query.isError && <Alert variant="error">{t("datasources.loadError")}</Alert>}
      {query.isSuccess && datasources.length === 0 && (
        <div className="flex flex-col items-center gap-3 rounded-xl border border-dashed py-16 text-center">
          <Database className="size-6 text-muted-foreground" aria-hidden />
          <p className="text-muted-foreground">{t("datasources.empty")}</p>
        </div>
      )}

      <ul className="grid gap-3">
        {datasources.map((ds) => (
          <li
            key={ds.id}
            aria-label={ds.name}
            className="grid gap-3 rounded-xl border bg-card p-4 text-card-foreground"
          >
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="grid gap-1">
                <h2 className="font-medium">{ds.name}</h2>
                <p className="break-all font-mono text-xs text-muted-foreground">{ds.url}</p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <Badge variant="outline">{dialectLabel(ds.dialect)}</Badge>
                <Badge variant={ds.execute ? "accent" : "secondary"}>
                  {ds.execute ? t("datasources.executes") : t("datasources.sqlOnly")}
                </Badge>
                <Badge variant="outline">
                  {t("chat.privacy", { label: privacyLabel(ds.privacy) })}
                </Badge>
                {ds.managed_by === "config" && (
                  <Badge variant="secondary">{t("datasources.managedByConfig")}</Badge>
                )}
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <p className="text-sm text-muted-foreground">
                {t("datasources.lastTest", { text: lastTestText(ds, results[ds.id]) })}
              </p>
              {isAdmin && (
                <div className="flex gap-2">
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={testingId === ds.id}
                    onClick={() => test.mutate(ds.id)}
                    aria-label={t("datasources.testConnectionAria", { name: ds.name })}
                  >
                    <Plug aria-hidden />{" "}
                    {testingId === ds.id ? t("datasources.testing") : t("datasources.testConnection")}
                  </Button>
                  {ds.managed_by !== "config" && (
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => openEditor({ mode: "edit", datasource: ds })}
                      aria-label={`${t("datasources.edit")} ${ds.name}`}
                    >
                      <Pencil aria-hidden /> {t("datasources.edit")}
                    </Button>
                  )}
                </div>
              )}
            </div>

            {results[ds.id] && <TestResultView result={results[ds.id]} />}
          </li>
        ))}
      </ul>

      <Dialog open={editing !== null} onOpenChange={(open) => !open && setEditing(null)}>
        <DialogContent className="max-h-[90vh] overflow-y-auto">
          {editing?.mode === "notReady" ? (
            <>
              <DialogHeader>
                <DialogTitle>{t("datasources.notReady.title")}</DialogTitle>
                <DialogDescription>{t("datasources.notReady.desc")}</DialogDescription>
              </DialogHeader>
              <Alert variant="errorBox" as="div" className="text-sm">
                {editing.error}
              </Alert>
              <div className="flex justify-end gap-2">
                <Button type="button" variant="outline" onClick={() => setEditing(null)}>
                  {t("datasources.notReady.close")}
                </Button>
                <Button
                  type="button"
                  disabled={retry.isPending}
                  onClick={() => retry.mutate(editing.datasource.id)}
                >
                  {retry.isPending
                    ? t("datasources.notReady.retrying")
                    : t("datasources.notReady.retry")}
                </Button>
              </div>
            </>
          ) : (
            <DialogHeader>
              <DialogTitle>
                {editing?.mode === "edit" ? t("datasources.editDialog") : t("datasources.newDialog")}
              </DialogTitle>
              <DialogDescription>{t("datasources.urlNote")}</DialogDescription>
            </DialogHeader>
          )}
          {(editing?.mode === "create" || editing?.mode === "edit") && (
            <DatasourceForm
              key={editing.mode === "edit" ? editing.datasource.id : "nueva"}
              datasource={editing.mode === "edit" ? editing.datasource : undefined}
              saving={save.isPending}
              error={save.error?.message ?? null}
              onSubmit={(input) => save.mutate(input)}
              onCancel={() => setEditing(null)}
            />
          )}
        </DialogContent>
      </Dialog>
    </section>
  );
}
