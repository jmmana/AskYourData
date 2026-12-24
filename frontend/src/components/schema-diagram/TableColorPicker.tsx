import { useI18n } from "@/lib/i18n";
import { SCHEMA_TABLE_PALETTE, type SchemaTableColorTheme } from "@/lib/schemaColors";

interface TableColorPickerProps {
  accent: SchemaTableColorTheme;
  isDark: boolean;
  locale: string;
  hasColorConflict: boolean;
  onPickColor: (colorId: string | null) => void;
}

/** Color de la tabla en el diagrama, con aviso si se confunde con una vecina. */
export function TableColorPicker({
  accent,
  isDark,
  locale,
  hasColorConflict,
  onPickColor,
}: TableColorPickerProps) {
  const { t } = useI18n();
  return (
    <div>
      <p className="mb-2 text-xs font-semibold text-foreground">
        {t("chat.diagramColorLabel")}
      </p>
      <div className="flex flex-wrap items-center gap-1.5" aria-label={t("chat.diagramColorLabel")}>
        {SCHEMA_TABLE_PALETTE.map((swatch) => {
          const swatchHex = isDark ? swatch.strokeDark : swatch.strokeLight;
          const active = accent.id === swatch.id;
          const label = locale === "en" ? swatch.labelEn : swatch.labelEs;
          return (
            <button
              key={swatch.id}
              type="button"
              title={label}
              aria-label={label}
              aria-pressed={active}
              onClick={() => onPickColor(swatch.id)}
              className={`size-5 rounded-full border transition-transform hover:scale-110 ${
                active
                  ? "scale-110 ring-2 ring-foreground/70 ring-offset-2 ring-offset-card"
                  : "border-white/70 dark:border-slate-800"
              }`}
              style={{ backgroundColor: swatchHex }}
            />
          );
        })}
        <button
          type="button"
          onClick={() => onPickColor(null)}
          className="ml-1 rounded-md border border-border px-2 py-0.5 text-[11px] font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground whitespace-nowrap shrink-0"
        >
          {t("chat.diagramColorAuto")}
        </button>
      </div>
      {hasColorConflict && (
        <p className="mt-1.5 text-[11px] text-amber-700 dark:text-amber-300">
          {t("chat.diagramColorTableConflict")}
        </p>
      )}
    </div>
  );
}
