import { useState, type FormEvent } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import type { Datasource, DatasourceInput, Dialect, Privacy } from "./api";
import { DIALECTS, PRIVACY_LEVELS, SUPPORTED_SCHEMES, detectDialect } from "./catalog";
import { SelectField } from "@/components/ui/select-field";
import { Alert } from "@/components/ui/alert";
import { useI18n } from "@/lib/i18n";

interface Props {
  /** Si viene, el formulario edita esa fuente; si no, crea una nueva. */
  datasource?: Datasource;
  saving: boolean;
  error: string | null;
  onSubmit: (input: DatasourceInput) => void;
  onCancel: () => void;
}

const selectClass =
  "flex h-9 w-full rounded-md border border-input bg-card px-3 py-1 text-sm disabled:opacity-50";

/**
 * Crear pide solo la URL: el backend deduce el motor y el nombre y publica el modelo leyendo
 * el esquema. El resto va en «Opciones avanzadas» con los valores por defecto de siempre.
 */
export function DatasourceForm({ datasource, saving, error, onSubmit, onCancel }: Props) {
  const { t, locale } = useI18n();
  const editing = datasource !== undefined;
  const [advancedOpen, setAdvancedOpen] = useState(editing);
  const [name, setName] = useState(datasource?.name ?? "");
  // "" = detectar desde la URL (solo al crear).
  const [dialect, setDialect] = useState<Dialect | "">(datasource?.dialect ?? "");
  const [url, setUrl] = useState("");
  const [execute, setExecute] = useState(datasource?.execute ?? true);
  const [maxRows, setMaxRows] = useState(String(datasource?.max_rows ?? 1000));
  const [timeout, setTimeoutSeconds] = useState(String(datasource?.timeout_seconds ?? 30));
  const [privacy, setPrivacy] = useState<Privacy>(datasource?.privacy ?? "schema");
  const [invalid, setInvalid] = useState<string | null>(null);

  const detected = detectDialect(url);
  const engineInfo = DIALECTS.find((d) => d.value === (dialect || detected?.dialect));
  const privacyInfo = PRIVACY_LEVELS.find((p) => p.value === privacy) ?? PRIVACY_LEVELS[0];

  function urlHint(): string {
    const keep = editing ? `${t("datasources.form.urlKeep")} ` : "";
    if (dialect && !editing) {
      return t("datasources.form.chosen", { engine: engineInfo?.label ?? dialect });
    }
    if (detected?.dialect) {
      const label = DIALECTS.find((d) => d.value === detected.dialect)?.label ?? detected.dialect;
      return keep + t("datasources.form.detected", { engine: label });
    }
    if (detected) {
      return t("datasources.form.unknownEngine", {
        scheme: detected.scheme,
        schemes: SUPPORTED_SCHEMES,
      });
    }
    return keep + t("datasources.form.urlHelp");
  }

  // Los límites siempre a la vista: quien conecta sabe qué se ejecuta y con qué topes.
  function limitsSummary(): string {
    if (!execute) return t("datasources.form.limitsSqlOnly");
    const rows = Number(maxRows);
    return t("datasources.form.limits", {
      rows: Number.isFinite(rows) ? new Intl.NumberFormat(locale).format(rows) : maxRows,
      seconds: timeout,
    });
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    const rows = Number(maxRows);
    const seconds = Number(timeout);
    if (!editing && !url.trim()) return setInvalid(t("datasources.form.errorUrl"));
    if (editing && !name.trim()) return setInvalid(t("datasources.form.errorName"));
    if (!Number.isInteger(rows) || rows < 1 || rows > 100_000)
      return setInvalid(t("datasources.form.errorRows"));
    if (!Number.isInteger(seconds) || seconds < 1 || seconds > 600)
      return setInvalid(t("datasources.form.errorTimeout"));
    setInvalid(null);
    onSubmit({
      // Al crear, sin nombre ni motor el backend usa el de la base y el de la URL.
      ...(name.trim() ? { name: name.trim() } : {}),
      ...(dialect ? { dialect } : {}),
      // En edición la URL solo se envía si se escribió una nueva.
      ...(url.trim() ? { url: url.trim() } : {}),
      execute,
      max_rows: rows,
      timeout_seconds: seconds,
      privacy,
    });
  }

  const message = invalid ?? error;
  const submitText = editing
    ? saving
      ? t("datasources.form.saving")
      : t("datasources.form.save")
    : saving
      ? t("datasources.form.connecting")
      : t("datasources.form.connect");

  return (
    <form onSubmit={handleSubmit} className="grid gap-4" noValidate>
      <div className="grid gap-1.5">
        <label htmlFor="ds-url" className="text-sm font-medium">
          {t("datasources.form.url")}
        </label>
        <Input
          id="ds-url"
          type="password"
          autoComplete="off"
          spellCheck={false}
          value={url}
          placeholder={editing ? datasource.url : t("datasources.form.urlPlaceholder")}
          onChange={(e) => setUrl(e.target.value)}
          aria-describedby="ds-url-help"
        />
        <p id="ds-url-help" aria-live="polite" className="text-xs text-muted-foreground">
          {urlHint()}
        </p>
      </div>

      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 rounded-md bg-muted/60 px-3 py-2 text-sm">
        <span id="ds-limits">{limitsSummary()}</span>
        <Button
          type="button"
          variant="link"
          className="h-auto p-0 font-medium text-foreground underline"
          aria-controls="ds-advanced"
          aria-expanded={advancedOpen}
          aria-describedby="ds-limits"
          onClick={() => setAdvancedOpen(true)}
        >
          {t("datasources.form.limitsChange")}
        </Button>
      </div>

      <details
        id="ds-advanced"
        open={advancedOpen}
        onToggle={(e) => setAdvancedOpen(e.currentTarget.open)}
        className="rounded-md border px-3 py-2"
      >
        <summary className="cursor-pointer text-sm font-medium">
          {t("datasources.form.advanced")}
        </summary>
        <div className="mt-3 grid gap-4">
          <div className="grid gap-1.5">
            <label htmlFor="ds-name" className="text-sm font-medium">
              {t("datasources.form.name")}
            </label>
            <Input
              id="ds-name"
              value={name}
              placeholder={editing ? undefined : t("datasources.form.namePlaceholder")}
              onChange={(e) => setName(e.target.value)}
            />
          </div>

          <div className="grid gap-1.5">
            <label htmlFor="ds-dialect" className="text-sm font-medium">
              {t("datasources.form.engine")}
            </label>
            <SelectField
              id="ds-dialect"
              className={selectClass}
              value={dialect}
              onChange={(e) => setDialect(e.target.value as Dialect | "")}
              aria-describedby={engineInfo ? "ds-dialect-help" : undefined}
            >
              {!editing && <option value="">{t("datasources.form.engineAuto")}</option>}
              {DIALECTS.map((d) => (
                <option key={d.value} value={d.value}>
                  {d.label}
                </option>
              ))}
            </SelectField>
            {engineInfo && (
              <p id="ds-dialect-help" className="text-xs text-muted-foreground">
                {t("datasources.form.engineHelp", {
                  engine: engineInfo.label,
                  example: engineInfo.urlExample,
                  driver: engineInfo.driver,
                })}
              </p>
            )}
          </div>

          <div className="flex items-start gap-3">
            <Switch id="ds-execute" checked={execute} onCheckedChange={setExecute} />
            <div className="grid gap-0.5">
              <label htmlFor="ds-execute" className="text-sm font-medium">
                {t("datasources.form.execute")}
              </label>
              <p className="text-xs text-muted-foreground">
                {execute ? t("datasources.form.executeOn") : t("datasources.form.executeOff")}
              </p>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div className="grid gap-1.5">
              <label htmlFor="ds-max-rows" className="text-sm font-medium">
                {t("datasources.form.maxRows")}
              </label>
              <Input
                id="ds-max-rows"
                type="number"
                min={1}
                max={100000}
                value={maxRows}
                onChange={(e) => setMaxRows(e.target.value)}
              />
            </div>
            <div className="grid gap-1.5">
              <label htmlFor="ds-timeout" className="text-sm font-medium">
                {t("datasources.form.timeout")}
              </label>
              <Input
                id="ds-timeout"
                type="number"
                min={1}
                max={600}
                value={timeout}
                onChange={(e) => setTimeoutSeconds(e.target.value)}
              />
            </div>
          </div>

          <div className="grid gap-1.5">
            <label htmlFor="ds-privacy" className="text-sm font-medium">
              {t("datasources.form.privacy")}
            </label>
            <SelectField
              id="ds-privacy"
              className={selectClass}
              value={privacy}
              onChange={(e) => setPrivacy(e.target.value as Privacy)}
            >
              {PRIVACY_LEVELS.map((p) => (
                <option key={p.value} value={p.value}>
                  {p.label}
                </option>
              ))}
            </SelectField>
            <p className="text-xs text-muted-foreground">{privacyInfo.help}</p>
          </div>
        </div>
      </details>

      {message && (
        <Alert variant="error" className="text-sm">
          {message}
        </Alert>
      )}

      <div className="flex justify-end gap-2">
        <Button type="button" variant="outline" onClick={onCancel}>
          {t("datasources.form.cancel")}
        </Button>
        <Button type="submit" disabled={saving}>
          {submitText}
        </Button>
      </div>
    </form>
  );
}
