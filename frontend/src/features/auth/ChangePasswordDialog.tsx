import { useId, useState } from "react";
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
import { useI18n } from "@/lib/i18n";
import { changePassword } from "./api";

/** Igual que en el servidor. */
const MIN_LENGTH = 8;

/** Cambiar la contraseña propia; las sesiones en otros dispositivos se cierran. */
export function ChangePasswordDialog({ onClose }: { onClose: () => void }) {
  const { t } = useI18n();
  const id = useId();
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [repeated, setRepeated] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [done, setDone] = useState(false);

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    if (next.length < MIN_LENGTH) return setError(t("password.tooShort", { min: MIN_LENGTH }));
    if (next !== repeated) return setError(t("password.mismatch"));
    setError(null);
    setSaving(true);
    try {
      await changePassword(current, next);
      setDone(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : t("password.failed"));
    } finally {
      setSaving(false);
    }
  }

  const fields = [
    ["current", "current-password", current, setCurrent],
    ["next", "new-password", next, setNext],
    ["repeated", "new-password", repeated, setRepeated],
  ] as const;

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="sm:max-w-md" closeLabel={t("password.close")}>
        <DialogHeader>
          <DialogTitle>{t("password.title")}</DialogTitle>
          <DialogDescription>{t(done ? "password.done" : "password.desc")}</DialogDescription>
        </DialogHeader>
        {done ? (
          <DialogFooter>
            <Button onClick={onClose}>{t("password.close")}</Button>
          </DialogFooter>
        ) : (
          <form className="flex flex-col gap-4" onSubmit={(event) => void onSubmit(event)}>
            {fields.map(([name, autoComplete, value, set]) => (
              <div key={name} className="flex flex-col gap-1.5">
                <label htmlFor={`${id}-${name}`} className="text-sm font-medium">
                  {t(`password.${name}`)}
                </label>
                <Input
                  id={`${id}-${name}`}
                  type="password"
                  autoComplete={autoComplete}
                  required
                  value={value}
                  onChange={(event) => set(event.target.value)}
                />
              </div>
            ))}
            {error && (
              <Alert variant="error" className="text-sm">
                {error}
              </Alert>
            )}
            <DialogFooter>
              <Button type="button" variant="outline" onClick={onClose}>
                {t("chat.cancel")}
              </Button>
              <Button type="submit" disabled={saving}>
                {t("password.submit")}
              </Button>
            </DialogFooter>
          </form>
        )}
      </DialogContent>
    </Dialog>
  );
}
