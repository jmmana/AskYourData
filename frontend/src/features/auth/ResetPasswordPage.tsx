import { useMutation } from "@tanstack/react-query";
import { useEffect, useState, type FormEvent } from "react";
import { Link, useLocation } from "react-router-dom";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useI18n } from "@/lib/i18n";
import { resetPassword } from "./api";
import { AskYourDataMark } from "./BrandIcons";

/** Igual que en el servidor. */
const MIN_LENGTH = 8;

/** Página a la que lleva el enlace del correo: `/restablecer#<token>`. */
export function ResetPasswordPage() {
  const { t } = useI18n();
  const location = useLocation();
  const [token] = useState(() => location.hash.slice(1));
  const [password, setPassword] = useState("");
  const [repeated, setRepeated] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const reset = useMutation({ mutationFn: () => resetPassword(token, password) });

  // Ya está en memoria: que no quede en la barra de direcciones ni en el historial.
  useEffect(() => {
    if (window.location.hash) window.history.replaceState(window.history.state, "", location.pathname);
  }, [location.pathname]);

  function onSubmit(event: FormEvent) {
    event.preventDefault();
    if (password.length < MIN_LENGTH)
      return setProblem(t("password.tooShort", { min: MIN_LENGTH }));
    if (password !== repeated) return setProblem(t("password.mismatch"));
    setProblem(null);
    reset.mutate();
  }

  const error = problem ?? (reset.error && (reset.error.message || t("password.failed")));
  const fields = [
    ["next", password, setPassword],
    ["repeated", repeated, setRepeated],
  ] as const;
  const toLogin = (
    <Button asChild className="w-full">
      <Link to="/login">{t("reset.login")}</Link>
    </Button>
  );

  return (
    <main className="flex min-h-screen items-center justify-center bg-background px-5">
      <div className="flex w-full max-w-[400px] flex-col gap-4 rounded-2xl border bg-card p-6 shadow-lg">
        <AskYourDataMark />
        <div>
          <h1 className="text-xl font-bold tracking-tight">{t("reset.title")}</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            {t(reset.isSuccess ? "reset.done" : token ? "reset.desc" : "reset.noToken")}
          </p>
        </div>
        {reset.isSuccess || !token ? (
          toLogin
        ) : (
          <form className="flex flex-col gap-4" onSubmit={onSubmit}>
            {fields.map(([name, value, set]) => (
              <div key={name} className="flex flex-col gap-1.5">
                <label htmlFor={`reset-${name}`} className="text-sm font-medium">
                  {t(`password.${name}`)}
                </label>
                <Input
                  id={`reset-${name}`}
                  type="password"
                  autoComplete="new-password"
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
            <Button type="submit" disabled={reset.isPending}>
              {t("password.submit")}
            </Button>
          </form>
        )}
      </div>
    </main>
  );
}
