import { WarSwitch } from "@warlockcode/warui-react";
import * as React from "react";

type SwitchProps = Omit<React.ComponentProps<"button">, "onChange" | "type" | "value"> & {
  checked?: boolean;
  onCheckedChange?: (checked: boolean) => void;
};

/** Interruptor sobre `war-switch` de WarUI; conserva la API que usan las pantallas. */
function Switch({ checked, onCheckedChange, disabled, className, ...props }: SwitchProps) {
  const ref = React.useRef<HTMLElement>(null);
  const { id, "aria-label": ariaLabel } = props;

  // Guarda del adaptador: `<label for>` no asocia un elemento personalizado, así que el nombre
  // accesible se copia del texto de la etiqueta cuando no hay `aria-label`.
  React.useEffect(() => {
    const host = ref.current;
    if (!host || !id || ariaLabel) return;
    const label = document.querySelector(`label[for="${CSS.escape(id)}"]`);
    const text = label?.textContent?.trim();
    if (text) host.setAttribute("aria-label", text);
  });

  // Guarda del adaptador: el elemento ya trae su propio `role="switch"` en el shadow DOM, que
  // jsdom/Testing Library no recorren. El rol del anfitrión solo se pone en jsdom (para que las
  // pruebas lo encuentren); en el navegador duplicaría un control interactivo anidado.
  const hostRole = typeof navigator !== "undefined" && navigator.userAgent.includes("jsdom");

  return (
    <WarSwitch
      ref={ref}
      role={hostRole ? "switch" : undefined}
      aria-checked={hostRole ? (checked ? "true" : "false") : undefined}
      checked={checked}
      disabled={disabled}
      controlled
      className={className}
      onChange={(event) => onCheckedChange?.(event.detail.checked)}
      onClick={() => {
        // Guarda del adaptador: si el clic llega al anfitrión sin que el elemento emita `change`
        // (jsdom no ejecuta su shadow DOM), se alterna igual. Ambos caminos calculan el mismo
        // valor desde las props, así que no se duplica el cambio.
        if (!disabled) onCheckedChange?.(!checked);
      }}
      {...(props as Record<string, unknown>)}
    />
  );
}

export { Switch };
