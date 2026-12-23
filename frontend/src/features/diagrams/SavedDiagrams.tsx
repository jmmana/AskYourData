import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useId, useState } from "react";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useI18n } from "@/lib/i18n";
import { applyDiagram, createDiagram, deleteDiagram, listDiagrams, updateDiagram } from "./api";
import { DeleteButton } from "./controls";

interface Props {
  datasourceId: string;
  tables: string[];
  /** La disposición actual cambió: hay que volver a montar el diagrama. */
  onApplied: () => void;
}

/** Disposiciones con nombre, compartidas con quien ve el modelo de esta fuente. */
export function SavedDiagrams({ datasourceId, tables, onApplied }: Props) {
  const { t, locale } = useI18n();
  const id = useId();
  const queryClient = useQueryClient();
  const [name, setName] = useState("");
  const [status, setStatus] = useState("");
  const queryKey = ["diagrams", datasourceId];
  const diagrams = useQuery({ queryKey, queryFn: () => listDiagrams(datasourceId) });
  const change = useMutation({
    mutationFn: ({ run }: { run: () => Promise<unknown>; done: string }) => run(),
    onMutate: () => setStatus(""),
    onSuccess: (_, { done }) => {
      setStatus(done);
      return queryClient.invalidateQueries({ queryKey });
    },
  });
  const error = change.error ?? diagrams.error;

  return (
    <div className="flex flex-col gap-4">
      <p className="text-xs text-muted-foreground">{t("diagrams.savedDesc")}</p>
      <form
        className="flex flex-col gap-1.5"
        onSubmit={(event) => {
          event.preventDefault();
          change.mutate(
            {
              run: () => createDiagram(datasourceId, name.trim(), tables),
              done: t("diagrams.savedDone", { name: name.trim() }),
            },
            { onSuccess: () => setName("") },
          );
        }}
      >
        <label htmlFor={id} className="text-xs font-medium">
          {t("diagrams.name")}
        </label>
        <div className="flex gap-2">
          <Input
            id={id}
            maxLength={255}
            value={name}
            onChange={(event) => setName(event.target.value)}
          />
          <Button type="submit" disabled={change.isPending || name.trim() === ""}>
            {t("diagrams.save")}
          </Button>
        </div>
      </form>
      {error && (
        <Alert variant="error" className="text-sm">
          {error.message}
        </Alert>
      )}
      <p role="status" className="text-xs text-muted-foreground empty:hidden">
        {status}
      </p>
      {diagrams.data?.length === 0 && (
        <p className="text-sm text-muted-foreground">{t("diagrams.noneSaved")}</p>
      )}
      <ul className="flex flex-col gap-2">
        {diagrams.data?.map((diagram) => (
          <li key={diagram.id} className="flex flex-col gap-1.5 rounded-lg border bg-card p-3">
            <p className="break-words text-sm font-medium">{diagram.name}</p>
            <p className="text-xs text-muted-foreground">
              {t("diagrams.updatedOn", {
                date: new Date(diagram.updated_at).toLocaleDateString(locale, {
                  dateStyle: "medium",
                }),
              })}
            </p>
            <div className="flex flex-wrap justify-end gap-1">
              <Button
                variant="outline"
                size="sm"
                onClick={() => {
                  applyDiagram(datasourceId, diagram);
                  setStatus(t("diagrams.opened", { name: diagram.name }));
                  onApplied();
                }}
              >
                {t("diagrams.open")}
              </Button>
              <Button
                variant="ghost"
                size="sm"
                onClick={() =>
                  change.mutate({
                    run: () => updateDiagram(datasourceId, diagram.id, tables),
                    done: t("diagrams.savedDone", { name: diagram.name }),
                  })
                }
              >
                {t("diagrams.overwrite")}
              </Button>
              <DeleteButton
                onDelete={() =>
                  change.mutate({ run: () => deleteDiagram(datasourceId, diagram.id), done: "" })
                }
              />
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}
