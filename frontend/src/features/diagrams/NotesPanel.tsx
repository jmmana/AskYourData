import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { SelectField } from "@/components/ui/select-field";
import type { SemanticRelationshipSummary, SemanticTableSummary } from "@/features/chat/api";
import { makeRelationKey } from "@/lib/diagramLayout";
import { useI18n } from "@/lib/i18n";
import {
  createComment,
  createNote,
  deleteNote,
  listComments,
  listNotes,
  replyComment,
  setResolved,
  updateNote,
} from "./api";
import type { Comment, Note, Target, Thread } from "./api";
import { DeleteButton, TextForm } from "./controls";

interface Props {
  datasourceId: string;
  tables: SemanticTableSummary[];
  relationships: SemanticRelationshipSummary[];
  /** El elemento elegido en el diagrama; sin elegir se ve todo. */
  target: Target | null;
  onTargetChange: (target: Target | null) => void;
}

const encode = (target: Target | null) =>
  target ? `${target.target_kind}:${target.target_ref}` : "";

function decode(value: string): Target | null {
  const [kind, ...ref] = value.split(":");
  return value === ""
    ? null
    : { target_kind: kind as Target["target_kind"], target_ref: ref.join(":") };
}

const option = (kind: Target["target_kind"], ref: string, label = ref) => ({
  value: encode({ target_kind: kind, target_ref: ref }),
  label,
});

const refLabel = (ref: string) => ref.replace("->", " → ");

/** Notas para la IA y comentarios entre personas, de un elemento o de todo el modelo. */
export function NotesPanel({ datasourceId, tables, relationships, target, onTargetChange }: Props) {
  const { t, locale } = useI18n();
  const queryClient = useQueryClient();
  const [editing, setEditing] = useState<string | null>(null);
  const [replying, setReplying] = useState<string | null>(null);
  const [showResolved, setShowResolved] = useState(false);
  const notes = useQuery({
    queryKey: ["diagram-notes", datasourceId],
    queryFn: () => listNotes(datasourceId),
  });
  const comments = useQuery({
    queryKey: ["diagram-comments", datasourceId],
    queryFn: () => listComments(datasourceId),
  });
  const change = useMutation({
    mutationFn: (action: () => Promise<unknown>) => action(),
    onSuccess: () =>
      Promise.all([
        queryClient.invalidateQueries({ queryKey: ["diagram-notes", datasourceId] }),
        queryClient.invalidateQueries({ queryKey: ["diagram-comments", datasourceId] }),
      ]),
  });

  // Al elegir una tabla se ve también lo de sus columnas.
  const matches = (item: Target) =>
    target === null ||
    encode(item) === encode(target) ||
    (target.target_kind === "table" &&
      item.target_kind === "column" &&
      item.target_ref.startsWith(`${target.target_ref}.`));
  const shownNotes = (notes.data ?? []).filter(matches);
  const threads = (comments.data ?? []).filter(matches);
  const resolvedCount = threads.filter((thread) => thread.resolved).length;
  const shownThreads = threads.filter((thread) => showResolved || !thread.resolved);

  const table =
    target && target.target_kind !== "relationship"
      ? tables.find(
          ({ name }) => name === target.target_ref || target.target_ref.startsWith(`${name}.`),
        )
      : undefined;
  const groups = [
    { label: t("diagrams.tables"), options: tables.map(({ name }) => option("table", name)) },
    {
      label: t("diagrams.columnsOf", { table: table?.name ?? "" }),
      options: (table?.columns ?? []).map(({ name }) =>
        option("column", `${table?.name}.${name}`, name),
      ),
    },
    {
      label: t("diagrams.relations"),
      options: relationships
        .map(makeRelationKey)
        .map((ref) => option("relationship", ref, refLabel(ref))),
    },
  ].filter((group) => group.options.length > 0);

  // De qué elemento es: solo hace falta cuando la lista mezcla varios.
  const tag = (item: Target) =>
    encode(item) !== encode(target) && (
      <button
        type="button"
        className="self-start break-all text-left text-xs font-medium text-primary hover:underline"
        onClick={() => onTargetChange(item)}
      >
        {refLabel(item.target_ref)}
      </button>
    );

  const note = (item: Note) => (
    <li key={item.id} className="flex flex-col gap-1.5 rounded-lg border bg-card p-3">
      {tag(item)}
      {editing === item.id ? (
        <TextForm
          label={t("diagrams.editNote")}
          submitLabel={t("diagrams.save")}
          initial={item.text}
          onCancel={() => setEditing(null)}
          onSubmit={async (text) => {
            await change.mutateAsync(() => updateNote(datasourceId, item.id, text));
            setEditing(null);
          }}
        />
      ) : (
        <>
          <p className="whitespace-pre-wrap break-words text-sm">{item.text}</p>
          <div className="flex justify-end gap-1">
            <Button variant="ghost" size="sm" onClick={() => setEditing(item.id)}>
              {t("diagrams.edit")}
            </Button>
            <DeleteButton onDelete={() => change.mutate(() => deleteNote(datasourceId, item.id))} />
          </div>
        </>
      )}
    </li>
  );

  const message = (item: Comment) => (
    <div>
      <p className="break-all text-xs text-muted-foreground">
        {item.author ?? t("diagrams.deletedUser")} ·{" "}
        {new Date(item.created_at).toLocaleString(locale, {
          dateStyle: "medium",
          timeStyle: "short",
        })}
      </p>
      <p className="whitespace-pre-wrap break-words text-sm">{item.text}</p>
    </div>
  );

  const thread = (item: Thread) => (
    <li key={item.id} className="flex flex-col gap-2 rounded-lg border bg-card p-3">
      {tag(item)}
      {message(item)}
      {item.replies.length > 0 && (
        <ul className="flex flex-col gap-2 border-l-2 pl-3">
          {item.replies.map((reply) => (
            <li key={reply.id}>{message(reply)}</li>
          ))}
        </ul>
      )}
      {replying === item.id ? (
        <TextForm
          label={t("diagrams.replyLabel")}
          submitLabel={t("diagrams.reply")}
          onCancel={() => setReplying(null)}
          onSubmit={async (text) => {
            await change.mutateAsync(() => replyComment(datasourceId, item.id, text));
            setReplying(null);
          }}
        />
      ) : (
        <div className="flex justify-end gap-1">
          <Button variant="ghost" size="sm" onClick={() => setReplying(item.id)}>
            {t("diagrams.reply")}
          </Button>
          <Button
            variant="ghost"
            size="sm"
            onClick={() => change.mutate(() => setResolved(datasourceId, item.id, !item.resolved))}
          >
            {t(item.resolved ? "diagrams.reopen" : "diagrams.resolve")}
          </Button>
        </div>
      )}
    </li>
  );

  const error = change.error ?? notes.error ?? comments.error;
  return (
    <div className="flex flex-col gap-5">
      <label className="flex flex-col gap-1.5 text-xs font-medium">
        {t("diagrams.target")}
        <SelectField
          className="h-9 w-full rounded-md border border-input bg-card px-2.5 text-sm font-normal"
          value={encode(target)}
          onChange={(event) => onTargetChange(decode(event.target.value))}
          options={[{ value: "", label: t("diagrams.wholeModel") }]}
          groups={groups}
        />
      </label>
      {error && (
        <Alert variant="error" className="text-sm">
          {error.message}
        </Alert>
      )}

      <section className="flex flex-col gap-2" aria-label={t("diagrams.notes")}>
        <h3 className="text-sm font-semibold">{t("diagrams.notes")}</h3>
        <p className="text-xs text-muted-foreground">{t("diagrams.notesDesc")}</p>
        {shownNotes.length > 0 && <ul className="flex flex-col gap-2">{shownNotes.map(note)}</ul>}
        {target && (
          <TextForm
            key={encode(target)}
            label={t("diagrams.newNote")}
            submitLabel={t("diagrams.addNote")}
            onSubmit={(text) => change.mutateAsync(() => createNote(datasourceId, target, text))}
          />
        )}
      </section>

      <section className="flex flex-col gap-2" aria-label={t("diagrams.comments")}>
        <h3 className="text-sm font-semibold">{t("diagrams.comments")}</h3>
        <p className="text-xs text-muted-foreground">{t("diagrams.commentsDesc")}</p>
        {shownThreads.length > 0 && (
          <ul className="flex flex-col gap-2">{shownThreads.map(thread)}</ul>
        )}
        {resolvedCount > 0 && (
          <Button
            variant="link"
            size="sm"
            className="self-start px-0"
            onClick={() => setShowResolved((shown) => !shown)}
          >
            {t(showResolved ? "diagrams.hideResolved" : "diagrams.showResolved", {
              count: resolvedCount,
            })}
          </Button>
        )}
        {target && (
          <TextForm
            key={encode(target)}
            label={t("diagrams.newComment")}
            submitLabel={t("diagrams.addComment")}
            onSubmit={(text) => change.mutateAsync(() => createComment(datasourceId, target, text))}
          />
        )}
      </section>
      {!target && <p className="text-xs text-muted-foreground">{t("diagrams.pickTarget")}</p>}
    </div>
  );
}
