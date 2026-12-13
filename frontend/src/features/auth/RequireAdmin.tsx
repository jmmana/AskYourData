import type { ReactNode } from "react";
import { Alert } from "@/components/ui/alert";
import { useI18n } from "@/lib/i18n";
import { useAuth } from "./AuthProvider";

/** Oculta la pantalla a quien no es administrador; el servidor impone el permiso de verdad. */
export function RequireAdmin({
  required,
  children,
}: {
  required: boolean;
  children: ReactNode;
}) {
  const { user } = useAuth();
  const { t } = useI18n();
  if (!required || user?.is_admin) return <>{children}</>;
  return (
    <Alert as="section" className="mx-auto max-w-md py-12 text-center">
      <h1 className="text-xl font-semibold tracking-tight">{t("auth.adminRequiredTitle")}</h1>
      <p className="mt-2 text-sm text-muted-foreground">{t("auth.adminRequiredDesc")}</p>
    </Alert>
  );
}
