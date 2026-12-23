import { useMutation } from "@tanstack/react-query";
import { ArrowDown, ArrowUp, Plus, X } from "lucide-react";
import { useId, useState } from "react";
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
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import type { SavedQuestion } from "@/features/chat/api";
import { useI18n } from "@/lib/i18n";
import { MAX_PANELS, saveDashboard, type Dashboard } from "./api";

interface DashboardFormProps {
  /** El tablero a editar, o `null` para crear uno. */
  dashboard: Dashboard | null;
  questions: SavedQuestion[];
  onSaved: (dashboard: Dashboard) => void;
  onClose: () => void;
}

/** Nombre y paneles de un tablero (qué preguntas guardadas y en qué orden), y si se comparte. */
export function DashboardForm({ dashboard, questions, onSaved, onClose }: DashboardFormProps) {
  const { t } = useI18n();
  const nameId = useId();
  const sharedId = useId();
  const [name, setName] = useState(dashboard?.name ?? "");
  const [chosen, setChosen] = useState(dashboard?.question_ids ?? []);
  const [shared, setShared] = useState(dashboard?.shared ?? false);
  const save = useMutation({
    mutationFn: () =>
      saveDashboard(dashboard?.id ?? null, { name: name.trim(), question_ids: chosen, shared }),
    onSuccess: onSaved,
  });

  const byId = new Map(questions.map((question) => [question.id, question]));
  const panels = chosen.flatMap((id) => byId.get(id) ?? []);
  const rest = questions.filter((question) => !chosen.includes(question.id));
  const full = chosen.length >= MAX_PANELS;

  function move(index: number, by: number) {
    const next = panels.map((panel) => panel.id);
    [next[index], next[index + by]] = [next[index + by], next[index]];
    setChosen(next);
  }

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[90dvh] overflow-y-auto" closeLabel={t("dashboards.close")}>
        <DialogHeader>
          <DialogTitle>{t(dashboard ? "dashboards.editTitle" : "dashboards.new")}</DialogTitle>
          <DialogDescription>{t("dashboards.formDesc", { max: MAX_PANELS })}</DialogDescription>
        </DialogHeader>
        <form
          className="flex min-w-0 flex-col gap-4"
          onSubmit={(event) => {
            event.preventDefault();
            if (name.trim()) save.mutate();
          }}
        >
          <div className="flex flex-col gap-1.5">
            <label htmlFor={nameId} className="text-sm font-medium">
              {t("dashboards.name")}
            </label>
            <Input
              id={nameId}
              value={name}
              maxLength={255}
              onChange={(event) => setName(event.target.value)}
            />
          </div>

          <section aria-label={t("dashboards.panels")} className="flex flex-col gap-1">
            <h3 className="text-sm font-medium">{t("dashboards.panels")}</h3>
            {panels.length === 0 && (
              <p className="text-sm text-muted-foreground">{t("dashboards.noPanels")}</p>
            )}
            <ol className="flex flex-col gap-1">
              {panels.map((panel, index) => (
                <li key={panel.id} className="flex items-center gap-1 rounded-md border px-2 py-1">
                  <span className="min-w-0 flex-1 truncate text-sm" title={panel.name}>
                    {panel.name}
                  </span>
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    className="size-7"
                    disabled={index === 0}
                    aria-label={t("dashboards.moveUp", { name: panel.name })}
                    onClick={() => move(index, -1)}
                  >
                    <ArrowUp aria-hidden />
                  </Button>
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    className="size-7"
                    disabled={index === panels.length - 1}
                    aria-label={t("dashboards.moveDown", { name: panel.name })}
                    onClick={() => move(index, 1)}
                  >
                    <ArrowDown aria-hidden />
                  </Button>
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    className="size-7"
                    aria-label={t("dashboards.removePanel", { name: panel.name })}
                    onClick={() => setChosen(chosen.filter((id) => id !== panel.id))}
                  >
                    <X aria-hidden />
                  </Button>
                </li>
              ))}
            </ol>
          </section>

          {rest.length > 0 && (
            <section aria-label={t("dashboards.available")} className="flex flex-col gap-1">
              <h3 className="text-sm font-medium">{t("dashboards.available")}</h3>
              <ul className="flex max-h-48 flex-col gap-0.5 overflow-y-auto">
                {rest.map((question) => (
                  <li key={question.id}>
                    <button
                      type="button"
                      disabled={full}
                      aria-label={t("dashboards.addPanel", { name: question.name })}
                      title={question.name}
                      onClick={() => setChosen([...chosen, question.id])}
                      className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-sm hover:bg-muted disabled:opacity-50"
                    >
                      <Plus className="size-4 shrink-0" aria-hidden />
                      <span className="truncate">{question.name}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          )}

          <div className="flex items-start gap-3">
            <Switch id={sharedId} checked={shared} onCheckedChange={setShared} />
            <div className="grid gap-0.5">
              <label htmlFor={sharedId} className="text-sm font-medium">
                {t("dashboards.share")}
              </label>
              <p className="text-xs text-muted-foreground">{t("dashboards.shareDesc")}</p>
            </div>
          </div>

          {save.isError && (
            <Alert variant="error" className="text-sm">
              {save.error.message}
            </Alert>
          )}
          <DialogFooter>
            <Button type="button" variant="outline" onClick={onClose}>
              {t("chat.cancel")}
            </Button>
            <Button type="submit" disabled={!name.trim() || save.isPending}>
              {t("chat.save")}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
