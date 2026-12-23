import { Input } from "@/components/ui/input";
import { useI18n } from "@/lib/i18n";

interface LoginCodeFieldProps {
  value: string;
  onChange: (value: string) => void;
  onBack: () => void;
}

/** Segundo paso de la entrada: el código de la app autenticadora o uno de recuperación. */
export function LoginCodeField({ value, onChange, onBack }: LoginCodeFieldProps) {
  const { t } = useI18n();
  return (
    <div className="flex flex-col gap-1.5">
      <label htmlFor="code" className="text-xs font-semibold text-slate-700 dark:text-slate-200">
        {t("auth.code")}
      </label>
      <Input
        id="code"
        autoComplete="one-time-code"
        autoFocus
        required
        maxLength={32}
        aria-describedby="code-hint"
        className="h-10 rounded-lg border-slate-200 bg-white font-mono text-sm tracking-widest text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
        value={value}
        onChange={(event) => onChange(event.target.value)}
      />
      <p id="code-hint" className="text-xs text-slate-500 dark:text-slate-400">
        {t("auth.codeHint")}
      </p>
      <button
        type="button"
        onClick={onBack}
        className="self-end text-xs font-medium text-[#4F46E5] transition-colors hover:text-[#4338CA] hover:underline dark:text-indigo-400"
      >
        {t("auth.codeBack")}
      </button>
    </div>
  );
}
