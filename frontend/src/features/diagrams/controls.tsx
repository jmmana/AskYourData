import { useId, useState } from "react";
import type { FormEvent } from "react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { useI18n } from "@/lib/i18n";

/** Igual que en el servidor (`NOTE_MAX`, `COMMENT_MAX`). */
const MAX_LENGTH = 2000;

interface TextFormProps {
  label: string;
  submitLabel: string;
  initial?: string;
  onSubmit: (text: string) => Promise<unknown>;
  onCancel?: () => void;
}

/** Texto con su botón; si falla, conserva lo escrito (el error lo muestra el panel). */
export function TextForm({ label, submitLabel, initial = "", onSubmit, onCancel }: TextFormProps) {
  const { t } = useI18n();
  const id = useId();
  const [text, setText] = useState(initial);
  const [saving, setSaving] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setSaving(true);
    try {
      await onSubmit(text.trim());
      setText("");
    } catch {
      // Ya está en el aviso del panel.
    } finally {
      setSaving(false);
    }
  }

  return (
    <form className="flex flex-col gap-1.5" onSubmit={(event) => void submit(event)}>
      <label htmlFor={id} className="text-xs font-medium">
        {label}
      </label>
      <Textarea
        id={id}
        className="min-h-16"
        maxLength={MAX_LENGTH}
        value={text}
        onChange={(event) => setText(event.target.value)}
      />
      <div className="flex justify-end gap-2">
        {onCancel && (
          <Button type="button" variant="ghost" size="sm" onClick={onCancel}>
            {t("chat.cancel")}
          </Button>
        )}
        <Button type="submit" size="sm" disabled={saving || text.trim() === ""}>
          {submitLabel}
        </Button>
      </div>
    </form>
  );
}

/** Borra al segundo clic; al salir del botón vuelve a pedir el primero. */
export function DeleteButton({ onDelete }: { onDelete: () => void }) {
  const { t } = useI18n();
  const [armed, setArmed] = useState(false);
  return (
    <Button
      type="button"
      variant={armed ? "destructive" : "ghost"}
      size="sm"
      onBlur={() => setArmed(false)}
      onClick={() => (armed ? onDelete() : setArmed(true))}
    >
      {t(armed ? "diagrams.confirmDelete" : "diagrams.delete")}
    </Button>
  );
}
