import { Bookmark } from "lucide-react";
import { useId, useState } from "react";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useI18n } from "@/lib/i18n";

export const MAX_SAVED_NAME = 255;

interface SaveQuestionProps {
  /** Nombre propuesto: la pregunta tal como se hizo. */
  suggestedName: string;
  /** Ya se guardó (lo recuerda la página: esta pieza se vuelve a montar al preguntar más). */
  saved: boolean;
  /** Guarda la pregunta; si falla, lanza con el motivo. */
  onSave: (name: string) => Promise<void>;
}

/** «Guardar pregunta»: pide un nombre y la deja en la barra lateral para repetirla sin IA. */
export function SaveQuestion({ suggestedName, saved, onSave }: SaveQuestionProps) {
  const { t } = useI18n();
  const nameId = useId();
  const [status, setStatus] = useState<"idle" | "naming" | "saving">("idle");
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);

  if (saved) {
    return (
      <span className="text-xs text-muted-foreground" role="status">
        {t("chat.savedDone")}
      </span>
    );
  }
  if (status === "idle") {
    return (
      <Button
        variant="ghost"
        size="sm"
        onClick={() => {
          setName(suggestedName.slice(0, MAX_SAVED_NAME));
          setStatus("naming");
        }}
      >
        <Bookmark aria-hidden /> {t("chat.saveQuestion")}
      </Button>
    );
  }
  return (
    <form
      className="flex w-full flex-col gap-2"
      onSubmit={(event) => {
        event.preventDefault();
        if (!name.trim()) return;
        setStatus("saving");
        setError(null);
        onSave(name.trim()).then(
          () => setStatus("idle"),
          (reason: unknown) => {
            setError(reason instanceof Error ? reason.message : t("chat.saveError"));
            setStatus("naming");
          },
        );
      }}
    >
      <label htmlFor={nameId} className="text-sm">
        {t("chat.saveNameLabel")}
      </label>
      <div className="flex flex-wrap gap-2">
        <Input
          id={nameId}
          autoFocus // el formulario puede abrirse por debajo del borde: el foco lo trae a la vista
          className="min-w-48 flex-1"
          value={name}
          maxLength={MAX_SAVED_NAME}
          onChange={(event) => setName(event.target.value)}
        />
        <Button type="submit" size="sm" disabled={!name.trim() || status === "saving"}>
          {t("chat.save")}
        </Button>
        <Button type="button" variant="ghost" size="sm" onClick={() => setStatus("idle")}>
          {t("chat.cancel")}
        </Button>
      </div>
      {error && (
        <Alert variant="error" className="text-sm">
          {error}
        </Alert>
      )}
    </form>
  );
}
