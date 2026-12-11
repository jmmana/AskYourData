import { Database, Lock } from "lucide-react";
import { useI18n } from "@/lib/i18n";
import { MotionInfographicPlayer } from "./MotionInfographicPlayer";

export function LoginShowcase() {
  const { t } = useI18n();

  return (
    <aside
      aria-label="AskYourData"
      className="relative hidden overflow-hidden bg-[#081224] text-slate-100 lg:col-span-7 lg:flex lg:flex-col lg:justify-center lg:px-6 lg:py-6 xl:px-10"
    >
      {/* Fondo atmosférico continuo que integra la animación en todo el espacio azul */}
      <div
        aria-hidden
        className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_top_left,rgba(37,99,235,0.2),transparent_55%),radial-gradient(ellipse_at_bottom_right,rgba(6,182,212,0.14),transparent_55%)]"
      />
      <svg aria-hidden className="pointer-events-none absolute inset-0 h-full w-full opacity-20">
        <defs>
          <pattern id="login-tech-grid" width="36" height="36" patternUnits="userSpaceOnUse">
            <path
              d="M 36 0 L 0 0 0 36"
              fill="none"
              stroke="rgba(56, 189, 248, 0.2)"
              strokeWidth="1"
            />
          </pattern>
        </defs>
        <rect width="100%" height="100%" fill="url(#login-tech-grid)" />
      </svg>

      {/* Base ancla limpia en la parte superior */}
      <div className="relative z-10 mb-4 px-2">
        <div className="flex items-center gap-2 text-xs font-medium text-cyan-300">
          <Database className="size-3.5" aria-hidden />
          <span>{t("auth.preview.anchorBadge")}</span>
          <span aria-hidden className="text-slate-600">·</span>
          <span className="inline-flex items-center gap-1 text-slate-400">
            <Lock className="size-3" aria-hidden />
            {t("auth.preview.readOnly")}
          </span>
        </div>
        <h2 className="mt-1.5 text-balance text-2xl font-semibold tracking-tight text-white xl:text-3xl">
          {t("auth.heroTitle")}
        </h2>
        <p className="mt-1 max-w-2xl text-sm text-slate-300">
          {t("auth.heroSubtitle")}
        </p>
      </div>

      {/* Animación completa ocupando el espacio azul del lado derecho */}
      <div className="relative z-10 w-full">
        <MotionInfographicPlayer className="rounded-xl shadow-2xl" />
      </div>
    </aside>
  );
}
