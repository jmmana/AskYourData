import { Map as MapIcon } from "lucide-react";
import { useI18n } from "@/lib/i18n";

/** Muestra u oculta el minimapa. */
export function MinimapButton({ open, onToggle }: { open: boolean; onToggle: () => void }) {
  const { t } = useI18n();
  return (
    <button
      type="button"
      onClick={onToggle}
      aria-label={t("chat.diagramMinimapToggle")}
      aria-expanded={open}
      title={t("chat.diagramMinimapToggle")}
      className={`inline-flex size-9 items-center justify-center rounded-lg border border-border shadow-sm backdrop-blur-sm transition-colors ${
        open ? "bg-[#4F46E5] text-white" : "bg-card/95 text-foreground hover:bg-muted"
      }`}
    >
      <MapIcon className="size-4" aria-hidden />
    </button>
  );
}
