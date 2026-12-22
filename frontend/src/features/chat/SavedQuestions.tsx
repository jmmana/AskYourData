import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Bookmark, Trash2 } from "lucide-react";
import { useState } from "react";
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
import { useI18n } from "@/lib/i18n";
import { deleteSavedQuestion, listSavedQuestions } from "./api";
import type { SavedQuestion } from "./api";
import { SAVED_QUESTIONS_KEY } from "./queryKeys";

/** Preguntas guardadas en la barra lateral: un clic la repite en una conversación nueva. */
export function SavedQuestions({ onRun }: { onRun: (question: SavedQuestion) => void }) {
  const { t } = useI18n();
  const client = useQueryClient();
  const saved = useQuery({ queryKey: SAVED_QUESTIONS_KEY, queryFn: listSavedQuestions });
  const [deleting, setDeleting] = useState<SavedQuestion | null>(null);
  const remove = useMutation({
    mutationFn: (id: string) => deleteSavedQuestion(id),
    onSuccess: () => {
      setDeleting(null);
      return client.invalidateQueries({ queryKey: SAVED_QUESTIONS_KEY });
    },
  });

  if (saved.isError) {
    return (
      <Alert variant="error" className="text-sm">
        {saved.error.message}
      </Alert>
    );
  }
  if (!saved.data?.length) return null;

  return (
    <section aria-label={t("chat.savedQuestions")} className="flex flex-col gap-1">
      <h2 className="px-2 text-xs font-medium uppercase text-muted-foreground">
        {t("chat.savedQuestions")}
      </h2>
      <ul className="flex flex-col gap-0.5">
        {saved.data.map((item) => (
          <li key={item.id} className="group flex items-center rounded-md hover:bg-muted">
            <button
              type="button"
              className="flex min-w-0 flex-1 items-center gap-2 px-2 py-1.5 text-left text-sm"
              title={item.kind === "sql" ? t("chat.savedFixedDates") : t("chat.savedRunHint")}
              onClick={() => onRun(item)}
            >
              <Bookmark className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
              <span className="truncate">{item.name}</span>
            </button>
            <Button
              variant="ghost"
              size="icon"
              className="size-7 shrink-0"
              aria-label={t("chat.savedDelete", { name: item.name })}
              onClick={() => {
                remove.reset();
                setDeleting(item);
              }}
            >
              <Trash2 />
            </Button>
          </li>
        ))}
      </ul>

      <Dialog open={deleting !== null} onOpenChange={(open) => !open && setDeleting(null)}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>{t("chat.savedDeleteTitle")}</DialogTitle>
            <DialogDescription>
              {t("chat.savedDeleteDesc", { name: deleting?.name ?? "" })}
            </DialogDescription>
          </DialogHeader>
          {remove.isError && (
            <Alert variant="error" className="text-sm">
              {remove.error.message}
            </Alert>
          )}
          <DialogFooter>
            <Button variant="outline" onClick={() => setDeleting(null)}>
              {t("chat.cancel")}
            </Button>
            <Button
              variant="destructive"
              disabled={remove.isPending}
              onClick={() => deleting && remove.mutate(deleting.id)}
            >
              {t("chat.confirmDelete")}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </section>
  );
}
