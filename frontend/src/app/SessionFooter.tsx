import { KeyRound, LogOut, ShieldCheck } from "lucide-react";
import { lazy, Suspense, useState } from "react";
import { Button } from "@/components/ui/button";
import { useAuth } from "@/features/auth/AuthProvider";
import { ChangePasswordDialog } from "@/features/auth/ChangePasswordDialog";
import { useI18n } from "@/lib/i18n";
import { cn } from "@/lib/utils";
import { PreferencesControls } from "./PreferencesControls";

// Trae el generador de QR: se descarga solo al abrirlo.
const TwoFactorDialog = lazy(() => import("@/features/auth/TwoFactorDialog"));

/** Pie del menú: preferencias, cuenta propia y cerrar sesión. */
export function SessionFooter({ collapsed = false }: { collapsed?: boolean }) {
  const { user, logout } = useAuth();
  const { t } = useI18n();
  const [changing, setChanging] = useState(false);
  const [twoFactor, setTwoFactor] = useState(false);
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
      <Button
        variant="ghost"
        size={collapsed ? "icon" : "sm"}
        className={cn(!collapsed && "justify-start")}
        title={collapsed ? t("twoFactor.title") : undefined}
        aria-label={collapsed ? t("twoFactor.title") : undefined}
        onClick={() => setTwoFactor(true)}
      >
        <ShieldCheck className="size-4" aria-hidden /> {!collapsed && t("twoFactor.title")}
      </Button>
      {changing && <ChangePasswordDialog onClose={() => setChanging(false)} />}
      {twoFactor && (
        <Suspense fallback={null}>
          <TwoFactorDialog onClose={() => setTwoFactor(false)} />
        </Suspense>
      )}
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
