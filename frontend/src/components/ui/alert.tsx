import * as React from "react";
import { cn } from "@/lib/utils";

type AlertVariant = "error" | "errorBox" | "warning" | "info";

const VARIANT_CLASSES: Record<AlertVariant, string> = {
  error: "text-destructive",
  errorBox: "rounded-md border border-destructive p-3",
  warning: "text-amber-700",
  info: "text-muted-foreground",
};

type AlertProps = React.HTMLAttributes<HTMLElement> & {
  /** Estilo del aviso; sin variante no añade clases. */
  variant?: AlertVariant;
  /** Elemento HTML que se renderiza (por defecto `p`). */
  as?: "p" | "div" | "section" | "ul";
  /** Por defecto `alert` (error, advertencia) o `status` (información). */
  role?: "alert" | "status";
};

/**
 * Aviso accesible. Conserva el `role` del uso original y deja el tamaño y el
 * resto de estilos en `className`. Una migración futura (p. ej. a WarUI) solo
 * debe cambiar este archivo.
 */
function Alert({ variant, as = "p", role, className, ...props }: AlertProps) {
  const Tag = as as React.ElementType;
  return (
    <Tag
      role={role ?? (variant === "info" ? "status" : "alert")}
      className={cn(variant && VARIANT_CLASSES[variant], className)}
      {...props}
    />
  );
}

export { Alert };
export type { AlertVariant };
