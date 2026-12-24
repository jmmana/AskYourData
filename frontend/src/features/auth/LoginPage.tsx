import { useQuery } from "@tanstack/react-query";
import { ChevronDown, Eye, EyeOff, KeyRound, Mail, Monitor, Moon, Sun } from "lucide-react";
import { useState } from "react";
import type { FormEvent, ReactNode } from "react";
import { Navigate, useLocation, useNavigate } from "react-router-dom";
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
import { useTheme } from "@/lib/theme";
import { AuthApiError, listLoginProviders, loginProviderUrl } from "./api";
import { useAuth } from "./AuthProvider";
import { AskYourDataMark, GoogleIcon, MicrosoftIcon } from "./BrandIcons";
import { LoginCodeField } from "./LoginCodeField";
import { LoginShowcase } from "./LoginShowcase";

type HelperDialogState =
  | { kind: "forgot" }
  | { kind: "register" }
  | null;

const PROVIDER_ICONS: Record<string, () => ReactNode> = {
  google: GoogleIcon,
  microsoft: MicrosoftIcon,
};

/** Motivos por los que el servidor devuelve a esta página (`?sso_error=`). */
const SSO_ERRORS: Record<string, TranslationKey> = {
  sso_cancelled: "auth.sso.cancelled",
  sso_expired: "auth.sso.expired",
  sso_no_account: "auth.sso.noAccount",
  sso_unverified: "auth.sso.unverified",
};

export function LoginPage() {
  const { status, login } = useAuth();
  const { theme, cycleTheme } = useTheme();
  const { locale, toggleLocale, t } = useI18n();
  const navigate = useNavigate();
  const location = useLocation();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const ssoError = new URLSearchParams(location.search).get("sso_error");
  const [error, setError] = useState<string | null>(
    ssoError && t(SSO_ERRORS[ssoError] ?? "auth.sso.failed"),
  );
  const providers = useQuery({ queryKey: ["login-providers"], queryFn: listLoginProviders });
  // Con dos pasos, la contraseña correcta lleva a pedir el código; `null` es que aún no se pide.
  const [code, setCode] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [helperDialog, setHelperDialog] = useState<HelperDialogState>(null);
  const from = (location.state as { from?: string } | null)?.from ?? "/";

  if (status === "authenticated") return <Navigate to={from} replace />;

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      await login(email, password, code ?? undefined);
      navigate(from, { replace: true });
    } catch (e) {
      if (e instanceof AuthApiError && e.code === "two_factor_required") return setCode("");
      setError(e instanceof Error ? e.message : t("auth.loginError"));
    } finally {
      setSubmitting(false);
    }
  }

  const themeLabel = t(`nav.theme.${theme}` as const);
  const langLabel = t(`nav.language.${locale}` as const);

  return (
    <div className="grid min-h-screen lg:grid-cols-12">
      <LoginShowcase />

      <main className="relative flex min-h-screen flex-col justify-between overflow-hidden bg-gradient-to-br from-[#f8faff] via-[#f4f7fc] to-[#edf2fb] px-5 py-6 text-slate-900 sm:px-8 lg:col-span-5 dark:bg-none dark:bg-slate-950 dark:text-slate-100">
        {/* Fondo geométrico tenue con nodos tecnológicos y líneas suaves */}
        <svg
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 h-full w-full opacity-75 dark:opacity-25"
        >
          <defs>
            <pattern id="login-right-grid" width="44" height="44" patternUnits="userSpaceOnUse">
              <path
                d="M 44 0 L 0 0 0 44"
                fill="none"
                stroke="rgba(148, 163, 184, 0.16)"
                strokeWidth="1"
              />
            </pattern>
          </defs>
          <rect width="100%" height="100%" fill="url(#login-right-grid)" />
          {/* Trazos circuitales y nodos pastel tenues */}
          <path
            d="M 28 650 L 95 650 Q 112 650 112 667 L 112 815 Q 112 832 129 832 L 190 832"
            fill="none"
            stroke="rgba(147, 197, 253, 0.45)"
            strokeWidth="1.5"
          />
          <circle cx="112" cy="740" r="5" fill="rgba(147, 197, 253, 0.55)" />
          <path
            d="M 520 340 L 460 340 Q 444 340 444 356 L 444 468 Q 444 484 428 484 L 380 484"
            fill="none"
            stroke="rgba(147, 197, 253, 0.42)"
            strokeWidth="1.5"
          />
          <g transform="translate(480, 326)" opacity="0.45" stroke="#94A3B8" strokeWidth="1.4" fill="none">
            <ellipse cx="10" cy="4" rx="8" ry="3" />
            <path d="M2 4 v6 c0 1.6 3.6 3 8 3 s8 -1.4 8 -3 v-6" />
            <path d="M2 10 v6 c0 1.6 3.6 3 8 3 s8 -1.4 8 -3 v-6" />
          </g>
        </svg>

        {/* Barra superior: esquina izquierda vacía, esquina derecha con tema e idioma */}
        <div className="relative z-10 flex items-center justify-end gap-2">
          <Button
            type="button"
            variant="ghost"
            size="icon"
            aria-label={t("nav.theme.cycle", { current: themeLabel })}
            title={t("nav.theme.cycle", { current: themeLabel })}
            onClick={cycleTheme}
            className="text-slate-600 hover:bg-slate-200/60 hover:text-slate-900 dark:text-slate-300 dark:hover:bg-slate-800 dark:hover:text-white"
          >
            {theme === "light" ? (
              <Sun className="size-4" aria-hidden />
            ) : theme === "dark" ? (
              <Moon className="size-4" aria-hidden />
            ) : (
              <Monitor className="size-4" aria-hidden />
            )}
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            aria-label={t("nav.language.toggle", { current: langLabel })}
            title={t("nav.language.toggle", { current: langLabel })}
            onClick={toggleLocale}
            className="h-8 gap-1 rounded-md border-slate-200 bg-white/90 px-2.5 text-xs font-semibold uppercase text-slate-700 shadow-xs hover:bg-white dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
          >
            <span>{locale}</span>
            <ChevronDown className="size-3.5 text-slate-400" aria-hidden />
          </Button>
        </div>

        {/* Tarjeta central de inicio de sesión */}
        <div className="relative z-10 mx-auto my-6 w-full max-w-[400px] rounded-2xl border border-slate-200/80 bg-white p-6 shadow-[0_20px_50px_-15px_rgba(15,23,42,0.12)] sm:p-7 dark:border-slate-800 dark:bg-card">
          {/* Encabezado interno con isotipo AskYourData */}
          <div className="flex items-center justify-center gap-2.5">
            <AskYourDataMark />
            <div className="min-w-0">
              <div className="text-[22px] font-extrabold tracking-tight leading-none text-slate-900 dark:text-white">
                Ask
                <span className="bg-gradient-to-r from-[#4F46E5] to-[#06B6D4] bg-clip-text text-transparent">
                  Your
                </span>
                Data
              </div>
              <p className="mt-1 text-[11px] font-medium text-slate-500 dark:text-slate-400">
                {t("auth.brandTagline")}
              </p>
            </div>
          </div>

          <h1 className="mt-5 text-[22px] font-bold tracking-tight text-slate-900 dark:text-slate-50">
            {t("auth.loginTitle")}
          </h1>
          <p className="mt-1 text-sm leading-snug text-slate-500 dark:text-slate-400">
            {t("auth.loginSubtitle")}
          </p>

          <form onSubmit={onSubmit} className="mt-5 flex flex-col gap-3.5">
            {code === null ? (
              <>
                <div className="flex flex-col gap-1.5">
                  <label htmlFor="email" className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                    {t("auth.email")}
                  </label>
                  <div className="relative">
                    <Mail
                      className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-slate-400"
                      aria-hidden
                    />
                    <Input
                      id="email"
                      type="email"
                      autoComplete="username"
                      placeholder="usuario@empresa.com"
                      required
                      className="h-10 rounded-lg border-slate-200 bg-white pl-9 text-sm text-slate-900 placeholder:text-slate-400 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                      value={email}
                      onChange={(e) => setEmail(e.target.value)}
                    />
                  </div>
                </div>

                <div className="flex flex-col gap-1.5">
                  <label htmlFor="password" className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                    {t("auth.password")}
                  </label>
                  <div className="relative">
                    <Input
                      id="password"
                      type={showPassword ? "text" : "password"}
                      autoComplete="current-password"
                      required
                      className="h-10 rounded-lg border-slate-200 bg-white pr-10 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                    />
                    <button
                      type="button"
                      aria-label={showPassword ? t("auth.hidePassword") : t("auth.showPassword")}
                      onClick={() => setShowPassword((prev) => !prev)}
                      className="absolute inset-y-0 right-0 flex w-10 items-center justify-center text-slate-400 transition-colors hover:text-slate-700 dark:hover:text-slate-200"
                    >
                      {showPassword ? (
                        <EyeOff className="size-4" aria-hidden />
                      ) : (
                        <Eye className="size-4" aria-hidden />
                      )}
                    </button>
                  </div>
                  <div className="flex justify-end">
                    <button
                      type="button"
                      onClick={() => setHelperDialog({ kind: "forgot" })}
                      className="text-xs font-medium text-[#4F46E5] transition-colors hover:text-[#4338CA] hover:underline dark:text-indigo-400"
                    >
                      {t("auth.forgotPassword")}
                    </button>
                  </div>
                </div>
              </>
            ) : (
              <LoginCodeField value={code} onChange={setCode} onBack={() => setCode(null)} />
            )}

            {error && (
              <Alert variant="error" className="text-sm">
                {error}
              </Alert>
            )}

            <Button
              type="submit"
              disabled={submitting}
              className="mt-0.5 h-10 w-full rounded-lg bg-[#4F46E5] text-sm font-medium text-white hover:bg-[#4338CA]"
            >
              {submitting ? t("auth.submitting") : t("auth.submit")}
            </Button>
          </form>

          {/* Solo las formas de entrar que quien administra configuró */}
          {providers.data && providers.data.length > 0 && (
            <>
              <div className="my-4 flex items-center gap-3">
                <div className="h-px flex-1 bg-slate-200 dark:bg-slate-800" />
                <span className="text-xs text-slate-500 dark:text-slate-400">
                  {t("auth.orContinueWith")}
                </span>
                <div className="h-px flex-1 bg-slate-200 dark:bg-slate-800" />
              </div>
              <div className="flex flex-col gap-2">
                {providers.data.map(({ id, name }) => {
                  const Icon = PROVIDER_ICONS[id];
                  return (
                    <a
                      key={id}
                      href={loginProviderUrl(id)}
                      className="flex h-9 w-full items-center justify-center gap-2.5 rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
                    >
                      {Icon ? <Icon /> : <KeyRound className="size-4 shrink-0" aria-hidden />}
                      <span className="truncate">{t("auth.sso.continueWith", { provider: name })}</span>
                    </a>
                  );
                })}
              </div>
            </>
          )}

          {/* Enlace inferior de registro */}
          <p className="mt-4 text-center text-xs text-slate-500 dark:text-slate-400">
            {t("auth.noAccount")}{" "}
            <button
              type="button"
              onClick={() => setHelperDialog({ kind: "register" })}
              className="font-medium text-[#4F46E5] transition-colors hover:text-[#4338CA] hover:underline dark:text-indigo-400"
            >
              {t("auth.register")}
            </button>
          </p>
        </div>

        {/* Esquina inferior vacía y limpia */}
        <div aria-hidden="true" className="h-2" />
      </main>

      {/* Diálogo informativo para recuperación de contraseña y registro */}
      <Dialog open={helperDialog !== null} onOpenChange={(open) => !open && setHelperDialog(null)}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>
              {helperDialog?.kind === "forgot"
                ? t("auth.helper.forgotTitle")
                : helperDialog?.kind === "register"
                  ? t("auth.helper.registerTitle")
                  : ""}
            </DialogTitle>
            <DialogDescription>
              {helperDialog?.kind === "forgot"
                ? t("auth.helper.forgotDesc")
                : helperDialog?.kind === "register"
                  ? t("auth.helper.registerDesc")
                  : ""}
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button type="button" onClick={() => setHelperDialog(null)}>
              {t("auth.helper.close")}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
