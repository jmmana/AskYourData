import { Languages, Monitor, Moon, Sun } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useI18n } from "@/lib/i18n";
import { useTheme, type ThemeMode } from "@/lib/theme";
import { cn } from "@/lib/utils";

const THEME_OPTIONS: { mode: ThemeMode; labelKey: "nav.theme.system" | "nav.theme.light" | "nav.theme.dark"; icon: typeof Sun }[] = [
  { mode: "system", labelKey: "nav.theme.system", icon: Monitor },
  { mode: "light", labelKey: "nav.theme.light", icon: Sun },
  { mode: "dark", labelKey: "nav.theme.dark", icon: Moon },
];

function ThemeIcon({ mode }: { mode: ThemeMode }) {
  if (mode === "light") return <Sun className="size-4 shrink-0" aria-hidden />;
  if (mode === "dark") return <Moon className="size-4 shrink-0" aria-hidden />;
  return <Monitor className="size-4 shrink-0" aria-hidden />;
}

/** Tema e idioma. */
export function PreferencesControls({ collapsed = false }: { collapsed?: boolean }) {
  const { theme, setTheme, cycleTheme } = useTheme();
  const { locale, setLocale, toggleLocale, t } = useI18n();

  if (collapsed) {
    const themeLabel = t(`nav.theme.${theme}` as const);
    const langLabel = t(`nav.language.${locale}` as const);
    return (
      <div className="flex flex-col items-center gap-1">
        <Button
          type="button"
          variant="ghost"
          size="icon"
          title={t("nav.theme.cycle", { current: themeLabel })}
          aria-label={t("nav.theme.cycle", { current: themeLabel })}
          onClick={cycleTheme}
        >
          <ThemeIcon mode={theme} />
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          title={t("nav.language.toggle", { current: langLabel })}
          aria-label={t("nav.language.toggle", { current: langLabel })}
          onClick={toggleLocale}
          className="text-xs font-semibold uppercase"
        >
          {locale}
        </Button>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-2" role="group" aria-label={t("nav.preferences")}>
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-muted-foreground">{t("nav.theme")}</span>
        <div
          role="group"
          aria-label={t("nav.theme")}
          className="inline-flex rounded-md border bg-muted p-0.5"
        >
          {THEME_OPTIONS.map(({ mode, labelKey, icon: Icon }) => {
            const active = theme === mode;
            const label = t(labelKey);
            return (
              <button
                key={mode}
                type="button"
                aria-label={label}
                aria-pressed={active}
                title={label}
                onClick={() => setTheme(mode)}
                className={cn(
                  "inline-flex items-center justify-center rounded px-2 py-1 text-xs font-medium transition-colors",
                  active
                    ? "bg-card text-foreground shadow-xs"
                    : "text-muted-foreground hover:text-foreground",
                )}
              >
                <Icon className="size-3.5" aria-hidden />
              </button>
            );
          })}
        </div>
      </div>

      <div className="flex items-center justify-between gap-2">
        <span className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
          <Languages className="size-3.5" aria-hidden />
          {t("nav.language")}
        </span>
        <div
          role="group"
          aria-label={t("nav.language")}
          className="inline-flex rounded-md border bg-muted p-0.5"
        >
          {(["es", "en"] as const).map((code) => {
            const active = locale === code;
            return (
              <button
                key={code}
                type="button"
                aria-label={`${code} · ${t(`nav.language.${code}`)}`}
                aria-pressed={active}
                onClick={() => setLocale(code)}
                className={cn(
                  "rounded px-2 py-0.5 text-xs font-medium uppercase transition-colors",
                  active
                    ? "bg-card text-foreground shadow-xs"
                    : "text-muted-foreground hover:text-foreground",
                )}
              >
                {code}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
