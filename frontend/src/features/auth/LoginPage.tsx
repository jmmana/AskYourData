import { ChevronDown, Eye, EyeOff, Mail, Monitor, Moon, Sun } from "lucide-react";
import { useState } from "react";
import type { FormEvent } from "react";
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
import { useI18n } from "@/lib/i18n";
import { useTheme } from "@/lib/theme";
import { useAuth } from "./AuthProvider";
import { LoginShowcase } from "./LoginShowcase";

type HelperDialogState =
  | { kind: "forgot" }
  | { kind: "register" }
  | { kind: "sso"; provider: string }
  | null;

function AskYourDataMark() {
  return (
    <svg
      viewBox="0 0 56 52"
      className="h-10 w-11 shrink-0"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="ayd-card-blue" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#6366F1" />
          <stop offset="100%" stopColor="#2563EB" />
        </linearGradient>
        <linearGradient id="ayd-card-cyan" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#3B82F6" />
          <stop offset="100%" stopColor="#06B6D4" />
        </linearGradient>
      </defs>
      {/* Burbuja frontal derecha / inferior */}
      <path
        d="M22 21 h22 a5 5 0 0 1 5 5 v13 a5 5 0 0 1 -5 5 h-6 l-4 4.5 v-4.5 h-12 a5 5 0 0 1 -5 -5 v-13 a5 5 0 0 1 5 -5z"
        fill="url(#ayd-card-cyan)"
        opacity="0.92"
      />
      {/* Burbuja principal izquierda con cilindro de base de datos */}
      <path
        d="M8 10 h21 a5 5 0 0 1 5 5 v17 a5 5 0 0 1 -5 5 h-11 l-5.5 5 v-5 h-4.5 a5 5 0 0 1 -5 -5 v-17 a5 5 0 0 1 5 -5z"
        fill="url(#ayd-card-blue)"
      />
      {/* Cilindro de base de datos */}
      <ellipse cx="18.5" cy="17.5" rx="7" ry="2.5" fill="#FFFFFF" />
      <path
        d="M11.5 21.2 c0 1.4 3.1 2.5 7 2.5 s7 -1.1 7 -2.5 v3.3 c0 1.4 -3.1 2.5 -7 2.5 s-7 -1.1 -7 -2.5z"
        fill="#FFFFFF"
        opacity="0.95"
      />
      <path
        d="M11.5 26.8 c0 1.4 3.1 2.5 7 2.5 s7 -1.1 7 -2.5 v3 c0 1.4 -3.1 2.5 -7 2.5 s-7 -1.1 -7 -2.5z"
        fill="#FFFFFF"
        opacity="0.9"
      />
      {/* Líneas de circuito con nodos tecnológicos */}
      <path
        d="M34 15 h6.5 l3 -3 M34 20 h10 M34 25 h7 l3 3"
        fill="none"
        stroke="#2563EB"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="44.5" cy="11.5" r="2" fill="#3B82F6" />
      <circle cx="45.5" cy="20" r="2" fill="#06B6D4" />
      <circle cx="45" cy="28.5" r="2" fill="#6366F1" />
    </svg>
  );
}

function GoogleIcon() {
  return (
    <svg viewBox="0 0 24 24" className="size-4 shrink-0" aria-hidden="true">
      <path
        fill="#4285F4"
        d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"
      />
      <path
        fill="#34A853"
        d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"
      />
      <path
        fill="#FBBC05"
        d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z"
      />
      <path
        fill="#EA4335"
        d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z"
      />
    </svg>
  );
}

function GitHubIcon() {
  return (
    <svg viewBox="0 0 24 24" className="size-4 shrink-0 fill-slate-900 dark:fill-white" aria-hidden="true">
      <path d="M12 1.5C6.2 1.5 1.5 6.2 1.5 12c0 4.64 3.01 8.57 7.18 9.96.52.1.72-.22.72-.5v-1.93c-2.92.63-3.54-1.24-3.54-1.24-.48-1.21-1.17-1.53-1.17-1.53-.95-.65.07-.64.07-.64 1.06.07 1.61 1.08 1.61 1.08.94 1.61 2.46 1.15 3.06.88.09-.68.37-1.15.67-1.41-2.33-.27-4.78-1.17-4.78-5.19 0-1.15.41-2.09 1.08-2.82-.11-.26-.47-1.33.1-2.78 0 0 .88-.28 2.89 1.08A10.1 10.1 0 0 1 12 6.57c.89 0 1.79.12 2.63.36 2.01-1.36 2.89-1.08 2.89-1.08.57 1.45.21 2.52.1 2.78.67.73 1.08 1.67 1.08 2.82 0 4.03-2.46 4.92-4.8 5.18.38.32.72.97.72 1.95v2.89c0 .28.19.61.73.5A10.51 10.51 0 0 0 22.5 12c0-5.8-4.7-10.5-10.5-10.5Z" />
    </svg>
  );
}

function MicrosoftIcon() {
  return (
    <svg viewBox="0 0 24 24" className="size-4 shrink-0" aria-hidden="true">
      <rect x="2" y="2" width="9.2" height="9.2" fill="#F25022" />
      <rect x="12.8" y="2" width="9.2" height="9.2" fill="#7FBA00" />
      <rect x="2" y="12.8" width="9.2" height="9.2" fill="#00A4EF" />
      <rect x="12.8" y="12.8" width="9.2" height="9.2" fill="#FFB900" />
    </svg>
  );
}

function AppleIcon() {
  return (
    <svg viewBox="0 0 24 24" className="size-4 shrink-0 fill-slate-950 dark:fill-white" aria-hidden="true">
      <path d="M16.36 12.63c-.02-2.25 1.84-3.34 1.92-3.39-1.05-1.53-2.68-1.74-3.25-1.77-1.37-.14-2.7.82-3.4.82-.71 0-1.79-.81-2.95-.78-1.5.02-2.9.88-3.67 2.22-1.58 2.74-.4 6.79 1.12 9.01.75 1.09 1.64 2.3 2.8 2.26 1.13-.04 1.56-.73 2.93-.73 1.36 0 1.76.73 2.94.7 1.22-.02 1.99-1.1 2.73-2.19.86-1.26 1.21-2.49 1.23-2.55-.03-.01-2.38-.92-2.4-3.6ZM14.13 5.99c.62-.76 1.04-1.8.92-2.85-.89.04-1.99.6-2.63 1.35-.57.66-1.07 1.73-.94 2.75 1 .08 2.02-.5 2.65-1.25Z" />
    </svg>
  );
}

function LinkedInIcon() {
  return (
    <svg viewBox="0 0 24 24" className="size-4 shrink-0" aria-hidden="true">
      <rect x="2" y="2" width="20" height="20" rx="3.5" fill="#0A66C2" />
      <path
        fill="#FFFFFF"
        d="M7.5 9.8h2.2v7H7.5v-7Zm1.1-3.5a1.28 1.28 0 1 1 0 2.56 1.28 1.28 0 0 1 0-2.56Zm3.1 3.5h2.1v.96h.03c.29-.55 1.01-1.14 2.08-1.14 2.23 0 2.64 1.47 2.64 3.38v3.8h-2.2v-3.37c0-.8-.02-1.84-1.12-1.84-1.12 0-1.29.88-1.29 1.78v3.43h-2.24v-7Z"
      />
    </svg>
  );
}

export function LoginPage() {
  const { status, login } = useAuth();
  const { theme, cycleTheme } = useTheme();
  const { locale, toggleLocale, t } = useI18n();
  const navigate = useNavigate();
  const location = useLocation();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [helperDialog, setHelperDialog] = useState<HelperDialogState>(null);
  const from = (location.state as { from?: string } | null)?.from ?? "/";

  if (status === "authenticated") return <Navigate to={from} replace />;

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      await login(email, password);
      navigate(from, { replace: true });
    } catch (e) {
      setError(e instanceof Error ? e.message : t("auth.loginError"));
    } finally {
      setSubmitting(false);
    }
  }

  const themeLabel = t(`nav.theme.${theme}` as const);
  const langLabel = t(`nav.language.${locale}` as const);

  const socialProviders = [
    { id: "google", label: t("auth.social.google"), name: "Google", Icon: GoogleIcon },
    { id: "github", label: t("auth.social.github"), name: "GitHub", Icon: GitHubIcon },
    { id: "microsoft", label: t("auth.social.microsoft"), name: "Microsoft", Icon: MicrosoftIcon },
    { id: "apple", label: t("auth.social.apple"), name: "Apple", Icon: AppleIcon },
    { id: "linkedin", label: t("auth.social.linkedin"), name: "LinkedIn", Icon: LinkedInIcon },
  ];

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

          {/* Separador discreto */}
          <div className="my-4 flex items-center gap-3">
            <div className="h-px flex-1 bg-slate-200 dark:bg-slate-800" />
            <span className="text-xs text-slate-400 dark:text-slate-500">
              {t("auth.orContinueWith")}
            </span>
            <div className="h-px flex-1 bg-slate-200 dark:bg-slate-800" />
          </div>

          {/* Botones de inicio de sesión social */}
          <div className="flex flex-col gap-2">
            {socialProviders.map(({ id, label, name, Icon }) => (
              <button
                key={id}
                type="button"
                onClick={() => setHelperDialog({ kind: "sso", provider: name })}
                className="flex h-9 w-full items-center justify-center gap-2.5 rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
              >
                <Icon />
                <span>{label}</span>
              </button>
            ))}
          </div>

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

      {/* Diálogo informativo para recuperación de contraseña, registro y proveedores SSO */}
      <Dialog open={helperDialog !== null} onOpenChange={(open) => !open && setHelperDialog(null)}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>
              {helperDialog?.kind === "forgot"
                ? t("auth.helper.forgotTitle")
                : helperDialog?.kind === "register"
                  ? t("auth.helper.registerTitle")
                  : helperDialog?.kind === "sso"
                    ? t("auth.helper.ssoTitle", { provider: helperDialog.provider })
                    : ""}
            </DialogTitle>
            <DialogDescription>
              {helperDialog?.kind === "forgot"
                ? t("auth.helper.forgotDesc")
                : helperDialog?.kind === "register"
                  ? t("auth.helper.registerDesc")
                  : helperDialog?.kind === "sso"
                    ? t("auth.helper.ssoDesc", { provider: helperDialog.provider })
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
