import { useMutation, useQuery } from "@tanstack/react-query";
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
import { useI18n } from "@/lib/i18n";
import { canRecoverPassword, requestPasswordReset } from "./api";

export type LoginHelp = "forgot" | "register";

interface LoginHelpDialogProps {
  kind: LoginHelp;
  /** Lo que ya se escribió en la página de entrada. */
  email: string;
  onClose: () => void;
}

function ForgotForm({ email: initial, onClose }: Omit<LoginHelpDialogProps, "kind">) {
  const { t } = useI18n();
  const id = useId();
  const [email, setEmail] = useState(initial);
  const send = useMutation({ mutationFn: () => requestPasswordReset(email) });
  if (send.isSuccess) {
    return (
      <>
        <p role="status" className="text-sm">
          {t("forgot.sent")}
        </p>
        <DialogFooter>
          <Button type="button" onClick={onClose}>
            {t("auth.helper.close")}
          </Button>
        </DialogFooter>
      </>
    );
  }
  return (
    <form
      className="flex flex-col gap-4"
      onSubmit={(event) => {
        event.preventDefault();
        send.mutate();
      }}
    >
      <div className="flex flex-col gap-1.5">
        <label htmlFor={id} className="text-sm font-medium">
          {t("auth.email")}
        </label>
        <Input
          id={id}
          type="email"
          autoComplete="username"
          required
          value={email}
          onChange={(event) => setEmail(event.target.value)}
        />
      </div>
      {send.error && (
        <Alert variant="error" className="text-sm">
          {send.error.message || t("twoFactor.failed")}
        </Alert>
      )}
      <DialogFooter>
        <Button type="button" variant="outline" onClick={onClose}>
          {t("chat.cancel")}
        </Button>
        <Button type="submit" disabled={send.isPending}>
          {t("forgot.send")}
        </Button>
      </DialogFooter>
    </form>
  );
}

/** Recuperar la contraseña o pedir acceso. Sin servidor de correo, dice a quién pedírselo. */
export function LoginHelpDialog({ kind, email, onClose }: LoginHelpDialogProps) {
  const { t } = useI18n();
  const recover = useQuery({
    queryKey: ["can-recover-password"],
    queryFn: canRecoverPassword,
    enabled: kind === "forgot",
  });
  const form = kind === "forgot" && recover.data === true;
  if (kind === "forgot" && recover.isPending) return null;
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <DialogTitle>
            {t(kind === "forgot" ? "auth.helper.forgotTitle" : "auth.helper.registerTitle")}
          </DialogTitle>
          <DialogDescription>
            {t(
              form
                ? "forgot.desc"
                : kind === "forgot"
                  ? "auth.helper.forgotDesc"
                  : "auth.helper.registerDesc",
            )}
          </DialogDescription>
        </DialogHeader>
        {form ? (
          <ForgotForm email={email} onClose={onClose} />
        ) : (
          <DialogFooter>
            <Button type="button" onClick={onClose}>
              {t("auth.helper.close")}
            </Button>
          </DialogFooter>
        )}
      </DialogContent>
    </Dialog>
  );
}
