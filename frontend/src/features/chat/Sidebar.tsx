import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { PanelLeftClose, Pencil, Plus, Trash2 } from "lucide-react";
import { useState } from "react";
import type { FormEvent } from "react";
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
import { useI18n, type TranslationKey } from "@/lib/i18n";
import { cn } from "@/lib/utils";
import { deleteConversation, listConversations, renameConversation } from "./api";
import type { ConversationSummary, SavedQuestion } from "./api";
import { groupConversations, type GroupLabel } from "./grouping";
import { CONVERSATIONS_KEY } from "./queryKeys";
import { SavedQuestions } from "./SavedQuestions";

const GROUP_LABEL_KEY: Record<GroupLabel, TranslationKey> = {
  Hoy: "chat.group.today",
  Ayer: "chat.group.yesterday",
  "Últimos 7 días": "chat.group.last7",
  Anteriores: "chat.group.older",
};

interface Props {
  activeId: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
  /** Se llama tras borrar, para que el chat deje de mostrar la conversación eliminada. */
  onDeleted: (id: string) => void;
  onRunSaved: (question: SavedQuestion) => void;
  /** `sheet`: dentro del menú de pantallas estrechas (siempre visible, a todo el ancho). */
  variant?: "fixed" | "sheet";
  /** Estado contraído en escritorio (`variant === "fixed"`). */
  collapsed?: boolean;
  /** Callback para contraer la barra lateral en escritorio. */
  onCollapse?: () => void;
}

export function Sidebar({
  activeId,
  onSelect,
  onNew,
  onDeleted,
  onRunSaved,
  variant = "fixed",
  collapsed = false,
  onCollapse,
}: Props) {
  const { t } = useI18n();
  const client = useQueryClient();
  const conversations = useQuery({ queryKey: CONVERSATIONS_KEY, queryFn: listConversations });
  const [renaming, setRenaming] = useState<ConversationSummary | null>(null);
  const [title, setTitle] = useState("");
  const [deleting, setDeleting] = useState<ConversationSummary | null>(null);

  const rename = useMutation({
    mutationFn: (input: { id: string; title: string }) => renameConversation(input.id, input.title),
    onSuccess: () => {
      setRenaming(null);
      return client.invalidateQueries({ queryKey: CONVERSATIONS_KEY });
    },
  });
  const remove = useMutation({
    mutationFn: (id: string) => deleteConversation(id),
    onSuccess: (_data, id) => {
      setDeleting(null);
      onDeleted(id);
      return client.invalidateQueries({ queryKey: CONVERSATIONS_KEY });
    },
  });

  if (variant === "fixed" && collapsed) {
    return null;
  }

  const groups = groupConversations(conversations.data ?? []);

  function submitRename(event: FormEvent) {
    event.preventDefault();
    const next = title.trim();
    if (renaming && next) rename.mutate({ id: renaming.id, title: next });
  }

  return (
    <aside
      aria-label={t("chat.conversations")}
      className={cn(
        "flex-col gap-3 overflow-y-auto bg-card p-3",
        variant === "fixed" ? "hidden w-60 shrink-0 border-r lg:flex" : "flex min-h-0 flex-1",
      )}
    >
      <div className="flex items-center gap-1.5">
        <Button variant="outline" size="sm" className="min-w-0 flex-1 justify-start" onClick={onNew}>
          <Plus aria-hidden />
          <span className="truncate">{t("chat.newConversation")}</span>
          <kbd className="ml-auto hidden text-xs text-muted-foreground sm:inline">Ctrl/⌘+K</kbd>
        </Button>
        {variant === "fixed" && onCollapse && (
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="size-8 shrink-0"
            aria-label={t("chat.hideHistory")}
            title={t("chat.hideHistory")}
            onClick={onCollapse}
          >
            <PanelLeftClose className="size-4" aria-hidden />
          </Button>
        )}
      </div>

      <SavedQuestions onRun={onRunSaved} />

      {conversations.isError && (
        <Alert variant="error" className="text-sm">
          {t("chat.loadConversationsError")}
        </Alert>
      )}
      {conversations.isSuccess && groups.length === 0 && (
        <p className="text-sm text-muted-foreground">{t("chat.noConversations")}</p>
      )}

      {groups.map((group) => {
        const groupTitle = t(GROUP_LABEL_KEY[group.label]);
        return (
          <section key={group.label} aria-label={groupTitle} className="flex flex-col gap-1">
            <h2 className="px-2 text-xs font-medium uppercase text-muted-foreground">
              {groupTitle}
            </h2>
            <ul className="flex flex-col gap-0.5">
              {group.items.map((item) => (
                <li
                  key={item.id}
                  className={cn(
                    "group flex items-center rounded-md hover:bg-muted",
                    item.id === activeId && "bg-accent text-accent-foreground",
                  )}
                >
                  <button
                    type="button"
                    className="min-w-0 flex-1 truncate px-2 py-1.5 text-left text-sm"
                    aria-current={item.id === activeId ? "true" : undefined}
                    onClick={() => onSelect(item.id)}
                  >
                    {item.title}
                  </button>
                  <Button
                    variant="ghost"
                    size="icon"
                    className="size-7 shrink-0"
                    aria-label={t("chat.rename", { title: item.title })}
                    onClick={() => {
                      setTitle(item.title);
                      rename.reset();
                      setRenaming(item);
                    }}
                  >
                    <Pencil />
                  </Button>
                  <Button
                    variant="ghost"
                    size="icon"
                    className="size-7 shrink-0"
                    aria-label={t("chat.delete", { title: item.title })}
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
          </section>
        );
      })}

      <Dialog open={renaming !== null} onOpenChange={(open) => !open && setRenaming(null)}>
        <DialogContent>
          <form onSubmit={submitRename} className="grid gap-4">
            <DialogHeader>
              <DialogTitle>{t("chat.renameTitle")}</DialogTitle>
              <DialogDescription>{t("chat.renameDesc")}</DialogDescription>
            </DialogHeader>
            <Input
              aria-label={t("chat.renameLabel")}
              value={title}
              maxLength={200}
              onChange={(event) => setTitle(event.target.value)}
            />
            {rename.isError && (
              <Alert variant="error" className="text-sm">
                {rename.error.message}
              </Alert>
            )}
            <DialogFooter>
              <Button type="button" variant="outline" onClick={() => setRenaming(null)}>
                {t("chat.cancel")}
              </Button>
              <Button type="submit" disabled={!title.trim() || rename.isPending}>
                {t("chat.save")}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>

      <Dialog open={deleting !== null} onOpenChange={(open) => !open && setDeleting(null)}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>{t("chat.deleteTitle")}</DialogTitle>
            <DialogDescription>
              {t("chat.deleteDesc", { title: deleting?.title ?? "" })}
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
    </aside>
  );
}
