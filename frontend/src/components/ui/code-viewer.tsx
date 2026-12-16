import { Check, Copy } from "lucide-react";
import * as React from "react";
import { Button } from "@/components/ui/button";
import { useI18n } from "@/lib/i18n";

const KEYWORDS = new Set(
  (
    "select from where group by order having limit offset join left right inner outer full cross " +
    "on as and or not in is null like between case when then else end union all distinct with " +
    "asc desc top over partition exists"
  ).split(" "),
);

const TOKEN =
  /(--[^\n]*|\/\*[\s\S]*?\*\/)|('(?:[^']|'')*')|(\b\d+(?:\.\d+)?\b)|(\b[A-Za-z_][A-Za-z0-9_]*\b)/g;

function highlight(sql: string) {
  const nodes: React.ReactNode[] = [];
  let last = 0;
  for (const match of sql.matchAll(TOKEN)) {
    const start = match.index;
    if (start > last) nodes.push(sql.slice(last, start));
    const [text, comment, string, number, word] = match;
    let className: string | null = null;
    if (comment) className = "text-muted-foreground italic";
    else if (string) className = "text-accent-foreground";
    else if (number) className = "text-foreground underline decoration-dotted";
    else if (word && KEYWORDS.has(word.toLowerCase())) className = "font-semibold text-primary";
    nodes.push(
      className ? (
        <span key={start} className={className}>
          {text}
        </span>
      ) : (
        text
      ),
    );
    last = start + text.length;
  }
  if (last < sql.length) nodes.push(sql.slice(last));
  return nodes;
}

/** Cuerpo del código de solo lectura (sin botón Copiar); lo implementa WarUI en la app completa. */
type WarCodeBody = React.ComponentType<Pick<CodeViewerProps, "code" | "language" | "dialect">>;

interface CodeViewerProps {
  code: string;
  /** Lenguaje del código; hoy solo `sql` tiene formato y resaltado. */
  language?: "sql" | "text";
  /** Dialecto SQL para formatear (sqlite, postgres, mysql, mssql…). */
  dialect?: string;
  /** Muestra el botón Copiar. */
  copy?: boolean;
}

/**
 * Visor de código de solo lectura. Es la frontera de adaptación: cuando WarUI publique
 * WarCodeView (#260) solo debe cambiar este archivo, manteniendo estas props.
 */
function CodeViewer({ code, language = "sql", dialect = "sql", copy = true }: CodeViewerProps) {
  const { t } = useI18n();
  // En la aplicación completa el cuerpo del código lo dibuja WarCodeView de WarUI (carga diferida);
  // en el embed ese módulo se sustituye por uno vacío y se queda el `<pre>` básico, sin WarUI.
  const [WarBody, setWarBody] = React.useState<WarCodeBody | null>(null);
  React.useEffect(() => {
    let cancelled = false;
    void import("@/components/ui/code-viewer-warui").then(({ warCodeBody }) => {
      if (!cancelled && warCodeBody) setWarBody(() => warCodeBody);
    });
    return () => {
      cancelled = true;
    };
  }, []);
  const [copied, setCopied] = React.useState(false);
  // El formateador pesa bastante: se descarga aparte y mientras tanto se muestra el código tal cual.
  const [formattedFor, setFormattedFor] = React.useState<{ source: string; text: string } | null>(
    null,
  );
  React.useEffect(() => {
    if (language !== "sql") return;
    let cancelled = false;
    void import("@/features/chat/formatSql").then(({ formatSql }) => {
      if (!cancelled) setFormattedFor({ source: code, text: formatSql(code, dialect) });
    });
    return () => {
      cancelled = true;
    };
  }, [code, dialect, language]);
  const shown = language === "sql" && formattedFor?.source === code ? formattedFor.text : code;

  async function copyCode() {
    try {
      await navigator.clipboard.writeText(shown);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false);
    }
  }

  return (
    <div className="flex flex-col gap-2">
      {copy && (
        <Button variant="ghost" size="sm" className="self-end" onClick={() => void copyCode()}>
          {copied ? <Check aria-hidden /> : <Copy aria-hidden />}
          {copied ? t("chat.copied") : t("chat.copy")}
        </Button>
      )}
      {WarBody ? (
        <WarBody code={shown} language={language} dialect={dialect} />
      ) : (
        <pre className="max-h-[60vh] overflow-auto rounded-md border bg-muted p-3 font-mono text-sm text-foreground">
          <code>{language === "sql" ? highlight(shown) : shown}</code>
        </pre>
      )}
    </div>
  );
}

export { CodeViewer };
export type { CodeViewerProps, WarCodeBody };
