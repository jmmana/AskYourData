import {
  KeyRound,
  Languages,
  LogOut,
  Menu,
  Monitor,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Sun,
} from "lucide-react";
import { useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetDescription, SheetTitle, SheetTrigger } from "@/components/ui/sheet";
import { useAuth } from "@/features/auth/AuthProvider";
import { ChangePasswordDialog } from "@/features/auth/ChangePasswordDialog";
import { useI18n } from "@/lib/i18n";
import { useTheme, type ThemeMode } from "@/lib/theme";
import { cn } from "@/lib/utils";
import { appRoutes } from "./routes";

const MENU_STORAGE_KEY = "askyourdata.menuCollapsed";

function readCollapsed(): boolean {
  try {
    return window.localStorage.getItem(MENU_STORAGE_KEY) === "true";
  } catch {
    return false;
  }
}

export function BrandLogo({ compact = false }: { compact?: boolean }) {
  const { resolvedTheme } = useTheme();
  if (compact) {
    return <img src="/icon.svg" alt="AskYourData" className="size-8 shrink-0" />;
  }
  const src = resolvedTheme === "dark" ? "/logo-dark.svg" : "/logo-light.svg";
  return <img src={src} alt="AskYourData" className="h-8 w-auto" />;
}

function Nav({ collapsed = false, onNavigate }: { collapsed?: boolean; onNavigate?: () => void }) {
  const { user } = useAuth();
  const { t } = useI18n();
  const visibleRoutes = appRoutes.filter((route) => !route.adminOnly || user?.is_admin);
  return (
    <nav aria-label={t("nav.principal")} className="flex flex-col gap-1">
      {visibleRoutes.map(({ path, titleKey, icon: Icon }) => {
        const label = t(titleKey);
        return (
          <NavLink
            key={path}
            to={path}
            title={collapsed ? label : undefined}
            aria-label={label}
            onClick={onNavigate}
            className={({ isActive }) =>
              cn(
                "flex items-center rounded-md py-2 text-sm font-medium transition-colors",
                collapsed ? "justify-center px-2" : "gap-3 px-3",
                isActive
                  ? "bg-indigo-50 text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-200"
                  : "text-muted-foreground hover:bg-muted hover:text-foreground",
              )
            }
          >
            <Icon className="size-4 shrink-0" aria-hidden />
            {collapsed ? <span className="sr-only">{label}</span> : <span className="truncate">{label}</span>}
          </NavLink>
        );
      })}
    </nav>
  );
}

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

function PreferencesControls({ collapsed = false }: { collapsed?: boolean }) {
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

function SessionFooter({ collapsed = false }: { collapsed?: boolean }) {
  const { user, logout } = useAuth();
  const { t } = useI18n();
  const [changing, setChanging] = useState(false);
  return (
    <div className={cn("mt-auto flex flex-col gap-3 border-t pt-4", collapsed && "items-center")}>
      <PreferencesControls collapsed={collapsed} />
      {!collapsed && user?.email && (
        <p className="truncate text-xs text-muted-foreground" title={user.email}>
          {user.email}
        </p>
      )}
      <Button
        variant="ghost"
        size={collapsed ? "icon" : "sm"}
        className={cn(!collapsed && "justify-start")}
        title={collapsed ? t("password.title") : undefined}
        aria-label={collapsed ? t("password.title") : undefined}
        onClick={() => setChanging(true)}
      >
        <KeyRound className="size-4" aria-hidden /> {!collapsed && t("password.title")}
      </Button>
      {changing && <ChangePasswordDialog onClose={() => setChanging(false)} />}
      {collapsed ? (
        <Button
          variant="ghost"
          size="icon"
          title={t("nav.logout")}
          aria-label={t("nav.logout")}
          onClick={() => void logout()}
        >
          <LogOut className="size-4" aria-hidden />
        </Button>
      ) : (
        <Button variant="ghost" size="sm" className="justify-start" onClick={() => void logout()}>
          <LogOut aria-hidden /> {t("nav.logout")}
        </Button>
      )}
    </div>
  );
}

export function Layout() {
  const { t } = useI18n();
  const [collapsed, setCollapsed] = useState<boolean>(readCollapsed);
  const [mobileOpen, setMobileOpen] = useState(false);

  function toggleCollapsed() {
    setCollapsed((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem(MENU_STORAGE_KEY, String(next));
      } catch {
        // Ignorar errores de almacenamiento.
      }
      return next;
    });
  }

  return (
    <div className="flex min-h-screen">
      <aside
        data-collapsed={collapsed ? "true" : "false"}
        className={cn(
          "hidden shrink-0 flex-col gap-6 border-r bg-card transition-[width] duration-200 md:flex",
          collapsed ? "w-16 items-center px-2 py-4" : "w-60 p-4",
        )}
      >
        <div
          className={cn(
            "flex items-center gap-2",
            collapsed ? "flex-col" : "w-full justify-between",
          )}
        >
          <BrandLogo compact={collapsed} />
          <Button
            type="button"
            variant="ghost"
            size="icon"
            onClick={toggleCollapsed}
            aria-expanded={!collapsed}
            aria-label={collapsed ? t("nav.expandMenu") : t("nav.collapseMenu")}
            title={collapsed ? t("nav.expandMenu") : t("nav.collapseMenu")}
          >
            {collapsed ? (
              <PanelLeftOpen className="size-4" aria-hidden />
            ) : (
              <PanelLeftClose className="size-4" aria-hidden />
            )}
          </Button>
        </div>
        <Nav collapsed={collapsed} />
        <SessionFooter collapsed={collapsed} />
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-16 items-center gap-3 border-b bg-card px-4 md:hidden">
          <Sheet open={mobileOpen} onOpenChange={setMobileOpen}>
            <SheetTrigger asChild>
              <Button variant="ghost" size="icon" aria-label={t("nav.openMenu")}>
                <Menu />
              </Button>
            </SheetTrigger>
            <SheetContent side="left" className="flex flex-col">
              <SheetTitle className="sr-only">{t("nav.menuTitle")}</SheetTitle>
              <SheetDescription className="sr-only">{t("nav.menuDesc")}</SheetDescription>
              <BrandLogo />
              <div className="mt-4 flex flex-1 flex-col gap-4">
                <Nav onNavigate={() => setMobileOpen(false)} />
                <SessionFooter />
              </div>
            </SheetContent>
          </Sheet>
          <BrandLogo />
        </header>
        <main className="flex-1 p-4 md:p-6">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
