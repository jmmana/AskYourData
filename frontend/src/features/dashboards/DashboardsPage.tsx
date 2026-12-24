import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { LayoutDashboard, Mail, Pencil, Plus, RefreshCw, Trash2, Users } from "lucide-react";
import { useState } from "react";
import type { ReactNode } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { SelectField } from "@/components/ui/select-field";
import { listSavedQuestions } from "@/features/chat/api";
import { SAVED_QUESTIONS_KEY } from "@/features/chat/queryKeys";
import { useI18n } from "@/lib/i18n";
import { deleteDashboard, listDashboards, type Dashboard } from "./api";
import { DashboardForm } from "./DashboardForm";
import { Panel, PANEL_KEY } from "./Panel";
import { ReportDialog } from "./ReportDialog";

const DASHBOARDS_KEY = ["dashboards"];

function Empty({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="mx-auto flex max-w-md flex-col items-center gap-3 py-16 text-center">
      <LayoutDashboard className="size-10 text-muted-foreground" aria-hidden />
      <p className="font-medium">{title}</p>
      {children}
    </div>
  );
}

/** Tableros: preguntas guardadas que se ven juntas, con los datos de ahora y sin usar IA. */
export function DashboardsPage() {
  const { t } = useI18n();
  const client = useQueryClient();
  const [params, setParams] = useSearchParams();
  const [form, setForm] = useState<"new" | "edit" | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [report, setReport] = useState(false);
  const dashboards = useQuery({ queryKey: DASHBOARDS_KEY, queryFn: listDashboards });
  const saved = useQuery({ queryKey: SAVED_QUESTIONS_KEY, queryFn: listSavedQuestions });

  const items = dashboards.data ?? [];
  const questions = saved.data ?? [];
  const current = items.find((item) => item.id === params.get("tablero")) ?? items[0] ?? null;
  const own = items.filter((item) => item.is_owner);
  const others = items.filter((item) => !item.is_owner);
  const panels = current?.questions ?? [];

  const remove = useMutation({
    mutationFn: (id: string) => deleteDashboard(id),
    onSuccess: () => {
      setDeleting(false);
      setParams({}, { replace: true });
      return client.invalidateQueries({ queryKey: DASHBOARDS_KEY });
    },
  });

  async function onSaved(dashboard: Dashboard) {
    await client.invalidateQueries({ queryKey: DASHBOARDS_KEY });
    setParams({ tablero: dashboard.id }, { replace: true });
    setForm(null);
  }

  const error = dashboards.error ?? saved.error;
  const loading = dashboards.isPending || saved.isPending;

  return (
    <div className="flex flex-col gap-4">
      <header className="flex flex-wrap items-center gap-2">
        <h1 className="mr-auto text-2xl font-bold tracking-tight">{t("route./tableros.title")}</h1>
        {items.length > 1 && (
          <SelectField
            aria-label={t("dashboards.choose")}
            className="h-9 max-w-full rounded-md border border-input bg-card px-3 text-sm"
            value={current?.id}
            onChange={(event) => setParams({ tablero: event.target.value })}
            options={own.map((item) => ({ value: item.id, label: item.name }))}
            groups={
              others.length > 0
                ? [
                    {
                      label: t("dashboards.sharedGroup"),
                      options: others.map((item) => ({
                        value: item.id,
                        label: `${item.name} (${item.owner})`,
                      })),
                    },
                  ]
                : []
            }
          />
        )}
        {!loading && !error && (own.length > 0 || questions.length > 0) && (
          <Button size="sm" onClick={() => setForm("new")}>
            <Plus aria-hidden /> {t("dashboards.new")}
          </Button>
        )}
      </header>

      {error && <Alert variant="error">{error.message}</Alert>}
      {loading && !error && <p role="status">{t("dashboards.loading")}</p>}

      {!loading && !error && !current && (
        <Empty title={t(questions.length ? "dashboards.empty" : "dashboards.noSaved")}>
          <p className="text-sm text-muted-foreground">
            {t(questions.length ? "dashboards.emptyDesc" : "dashboards.noSavedDesc")}
          </p>
          {questions.length === 0 && (
            <Button asChild variant="outline">
              <Link to="/chat">{t("dashboards.goToChat")}</Link>
            </Button>
          )}
        </Empty>
      )}

      {!loading && !error && current && (
        <>
          <div className="flex flex-wrap items-center gap-2">
            <div className="mr-auto min-w-0">
              <p className="break-words text-lg font-semibold">{current.name}</p>
              {current.shared && (
                <p className="flex items-center gap-1.5 break-words text-sm text-muted-foreground">
                  <Users className="size-4 shrink-0" aria-hidden />
                  {current.is_owner
                    ? t("dashboards.sharedByMe")
                    : t("dashboards.sharedBy", { owner: current.owner })}
                </p>
              )}
            </div>
            {panels.length > 0 && (
              <>
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => void client.resetQueries({ queryKey: [PANEL_KEY] })}
                >
                  <RefreshCw aria-hidden /> {t("dashboards.refresh")}
                </Button>
                <Button size="sm" variant="outline" onClick={() => setReport(true)}>
                  <Mail aria-hidden /> {t("report.open")}
                </Button>
              </>
            )}
            {current.is_owner && (
              <>
                <Button size="sm" variant="outline" onClick={() => setForm("edit")}>
                  <Pencil aria-hidden /> {t("dashboards.edit")}
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => {
                    remove.reset();
                    setDeleting(true);
                  }}
                >
                  <Trash2 aria-hidden /> {t("dashboards.delete")}
                </Button>
              </>
            )}
          </div>
          {current.hidden_panels > 0 && (
            <p className="text-sm text-muted-foreground">
              {t("dashboards.hiddenPanels", { count: current.hidden_panels })}
            </p>
          )}
          {panels.length === 0 ? (
            <Empty title={t("dashboards.noPanels")}>
              <p className="text-sm text-muted-foreground">{t("dashboards.noPanelsDesc")}</p>
            </Empty>
          ) : (
            <div className="grid grid-cols-1 items-start gap-4 xl:grid-cols-2">
              {panels.map((question) => (
                <Panel key={question.id} question={question} />
              ))}
            </div>
          )}
        </>
      )}

      {form && (
        <DashboardForm
          dashboard={form === "edit" ? current : null}
          questions={questions}
          onSaved={(dashboard) => void onSaved(dashboard)}
          onClose={() => setForm(null)}
        />
      )}

      {report && current && <ReportDialog dashboard={current} onClose={() => setReport(false)} />}

      <Dialog open={deleting} onOpenChange={setDeleting}>
        <DialogContent closeLabel={t("dashboards.close")}>
          <DialogHeader>
            <DialogTitle>{t("dashboards.deleteTitle")}</DialogTitle>
            <DialogDescription>
              {t(current?.shared ? "dashboards.deleteSharedDesc" : "dashboards.deleteDesc", {
                name: current?.name ?? "",
              })}
            </DialogDescription>
          </DialogHeader>
          {remove.isError && (
            <Alert variant="error" className="text-sm">
              {remove.error.message}
            </Alert>
          )}
          <DialogFooter>
            <Button variant="outline" onClick={() => setDeleting(false)}>
              {t("chat.cancel")}
            </Button>
            <Button
              variant="destructive"
              disabled={remove.isPending}
              onClick={() => current && remove.mutate(current.id)}
            >
              {t("chat.confirmDelete")}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
