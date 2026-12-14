import { BookOpen, Database, GitFork, Mic, Plus, Send, X } from "lucide-react";
import { useEffect, useState } from "react";
import type { KeyboardEvent } from "react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import type { QuestionBankCategory, QuestionBankItem } from "./suggestions";

export interface ComposerLabels {
  question: string;
  placeholder: string;
  send: string;
  cancel: string;
}

const DEFAULT_LABELS: ComposerLabels = {
  question: "Pregunta",
  placeholder: "Escribe tu pregunta sobre los datos aquí… (usa Enter para enviar)",
  send: "Enviar",
  cancel: "Cancelar",
};

interface SpeechRecognitionAlternativeLike {
  transcript: string;
}

interface SpeechRecognitionResultLike {
  [index: number]: SpeechRecognitionAlternativeLike | undefined;
}

interface SpeechRecognitionEventLike {
  results: {
    [index: number]: SpeechRecognitionResultLike | undefined;
  };
}

interface SpeechRecognitionInstance {
  lang: string;
  interimResults: boolean;
  maxAlternatives: number;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: (() => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

type SpeechRecognitionCtor = new () => SpeechRecognitionInstance;

interface Props {
  busy: boolean;
  disabled?: boolean;
  labels?: ComposerLabels;
  onSend: (message: string) => void;
  onCancel: () => void;
  onNew?: () => void;
  onOpenDiagram?: () => void;
  questionBank?: QuestionBankItem[];
  questionBankLabel?: string;
  questionBankTitle?: string;
  questionBankHint?: string;
  questionBankCloseLabel?: string;
  newLabel?: string;
  diagramLabel?: string;
  schemaLabel?: string;
  voiceLabel?: string;
  voiceUnsupportedLabel?: string;
  exampleHint?: string;
  examplePrompt?: string;
  locale?: string;
}

export function Composer({
  busy,
  disabled = false,
  labels = DEFAULT_LABELS,
  onSend,
  onCancel,
  onNew,
  onOpenDiagram,
  questionBank = [],
  questionBankLabel = "Banco de preguntas",
  questionBankTitle = "Banco de preguntas demo",
  questionBankHint = "Elige una pregunta para probar tablas, grilla modal y gráficos interactivos",
  questionBankCloseLabel = "Cerrar banco de preguntas",
  newLabel = "Nueva conversación",
  diagramLabel = "Diagrama",
  schemaLabel = "Tablas del esquema",
  voiceLabel = "Dictar pregunta",
  voiceUnsupportedLabel = "El dictado por voz no está disponible en este navegador.",
  exampleHint,
  examplePrompt,
  locale = "es",
}: Props) {
  const [value, setValue] = useState("");
  const [listening, setListening] = useState(false);
  const [voiceNote, setVoiceNote] = useState<string | null>(null);
  const [bankOpen, setBankOpen] = useState(false);
  const [bankFilter, setBankFilter] = useState<QuestionBankCategory | "all">("all");

  // El campo está deshabilitado durante el turno y no recibe teclas: Esc se escucha en el documento.
  useEffect(() => {
    if (!busy) return;
    function onKey(event: globalThis.KeyboardEvent) {
      if (event.key === "Escape") onCancel();
    }
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [busy, onCancel]);

  function submit() {
    const message = value.trim();
    if (!message || busy || disabled) return;
    onSend(message);
    setValue("");
    setVoiceNote(null);
    setBankOpen(false);
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  }

  function handleVoiceClick() {
    setVoiceNote(null);
    const win = window as unknown as {
      SpeechRecognition?: SpeechRecognitionCtor;
      webkitSpeechRecognition?: SpeechRecognitionCtor;
    };
    const Recognition = win.SpeechRecognition ?? win.webkitSpeechRecognition;
    if (!Recognition) {
      setVoiceNote(voiceUnsupportedLabel);
      return;
    }
    try {
      const rec = new Recognition();
      rec.lang = locale === "en" ? "en-US" : "es-CO";
      rec.interimResults = false;
      rec.maxAlternatives = 1;
      setListening(true);
      rec.onresult = (event) => {
        const transcript = event.results[0]?.[0]?.transcript?.trim();
        if (transcript) {
          setValue((prev) => (prev ? `${prev} ${transcript}` : transcript));
        }
      };
      rec.onerror = () => setListening(false);
      rec.onend = () => setListening(false);
      rec.start();
    } catch {
      setListening(false);
      setVoiceNote(voiceUnsupportedLabel);
    }
  }

  const filteredBank =
    bankFilter === "all"
      ? questionBank
      : questionBank.filter((item) => item.category === bankFilter);

  const filterTabs: { id: QuestionBankCategory | "all"; label: string }[] =
    locale === "en"
      ? [
          { id: "all", label: "All" },
          { id: "tables", label: "Tables" },
          { id: "charts", label: "Charts" },
          { id: "kpis", label: "KPIs" },
          { id: "interactive", label: "Demo" },
        ]
      : [
          { id: "all", label: "Todas" },
          { id: "tables", label: "Tablas" },
          { id: "charts", label: "Gráficos" },
          { id: "kpis", label: "KPIs" },
          { id: "interactive", label: "Demo" },
        ];

  return (
    <div className="bg-background/95 px-4 pb-4 pt-2">
      {bankOpen && questionBank.length > 0 && (
        <div className="mx-auto mb-2 w-full max-w-3xl overflow-hidden rounded-2xl border bg-card shadow-lg">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b bg-muted/30 px-3.5 py-2.5">
            <div className="min-w-0">
              <p className="text-xs font-semibold text-foreground">{questionBankTitle}</p>
              <p className="text-xs text-muted-foreground">{questionBankHint}</p>
            </div>
            <button
              type="button"
              onClick={() => setBankOpen(false)}
              aria-label={questionBankCloseLabel}
              className="inline-flex size-7 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
            >
              <X className="size-4" aria-hidden />
            </button>
          </div>
          <div className="flex flex-wrap gap-1 border-b px-3.5 py-2">
            {filterTabs.map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setBankFilter(tab.id)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                  bankFilter === tab.id
                    ? "bg-[#4F46E5] text-white"
                    : "bg-muted/60 text-muted-foreground hover:text-foreground"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
          <div className="grid max-h-64 grid-cols-1 gap-2 overflow-y-auto p-3 sm:grid-cols-2">
            {filteredBank.map((item) => (
              <button
                key={item.id}
                type="button"
                disabled={busy || disabled}
                onClick={() => {
                  setBankOpen(false);
                  onSend(item.prompt);
                }}
                className="flex flex-col gap-0.5 rounded-xl border bg-background/70 p-2.5 text-left transition-colors hover:border-indigo-400 hover:bg-muted/40 disabled:opacity-50"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate text-xs font-semibold text-foreground">
                    {item.title}
                  </span>
                  <span className="shrink-0 rounded bg-muted px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground">
                    {item.categoryLabel}
                  </span>
                </div>
                <span className="line-clamp-1 text-xs text-muted-foreground">
                  {item.description}
                </span>
              </button>
            ))}
          </div>
        </div>
      )}

      <form
        className="mx-auto w-full max-w-3xl overflow-hidden rounded-2xl border bg-card shadow-[0_10px_30px_-14px_rgba(15,23,42,0.12)] dark:shadow-none"
        onSubmit={(event) => {
          event.preventDefault();
          submit();
        }}
      >
        {(onNew || onOpenDiagram || questionBank.length > 0) && (
          <div className="flex items-center justify-between gap-2 border-b border-border/60 px-3 py-1.5">
            <div className="flex items-center gap-1">
              {onNew && (
                <button
                  type="button"
                  onClick={onNew}
                  aria-label={newLabel}
                  title={newLabel}
                  className="inline-flex size-7 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
                >
                  <Plus className="size-4" aria-hidden />
                </button>
              )}
              {onOpenDiagram && (
                <button
                  type="button"
                  onClick={onOpenDiagram}
                  aria-label={schemaLabel}
                  title={schemaLabel}
                  className="inline-flex size-7 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
                >
                  <Database className="size-3.5" aria-hidden />
                </button>
              )}
            </div>

            <div className="flex items-center gap-1.5">
              {questionBank.length > 0 && (
                <button
                  type="button"
                  onClick={() => setBankOpen((prev) => !prev)}
                  aria-expanded={bankOpen}
                  className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    bankOpen
                      ? "border-indigo-500 bg-indigo-50 text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300"
                      : "border-border/80 bg-background/70 text-foreground hover:bg-muted"
                  }`}
                >
                  <BookOpen className="size-3.5 text-muted-foreground" aria-hidden />
                  <span>{questionBankLabel}</span>
                </button>
              )}
              {onOpenDiagram && (
                <button
                  type="button"
                  onClick={onOpenDiagram}
                  className="inline-flex items-center gap-1.5 rounded-md border border-border/80 bg-background/70 px-2.5 py-1 text-xs font-medium text-foreground transition-colors hover:bg-muted whitespace-nowrap shrink-0"
                >
                  <GitFork className="size-3.5 text-muted-foreground" aria-hidden />
                  <span>{diagramLabel}</span>
                </button>
              )}
            </div>
          </div>
        )}

        <div className="flex items-end gap-2 px-3 py-2">
          <Textarea
            aria-label={labels.question}
            placeholder={labels.placeholder}
            rows={1}
            className="min-h-10 flex-1 resize-none border-0 bg-transparent px-1 py-2 text-sm shadow-none focus-visible:ring-0"
            value={value}
            disabled={busy || disabled}
            onChange={(event) => setValue(event.target.value)}
            onKeyDown={onKeyDown}
          />
          <button
            type="button"
            onClick={handleVoiceClick}
            disabled={busy || disabled}
            aria-label={voiceLabel}
            title={voiceLabel}
            className={`inline-flex size-9 shrink-0 items-center justify-center rounded-xl transition-colors ${
              listening
                ? "bg-indigo-100 text-indigo-700 dark:bg-indigo-950 dark:text-indigo-300"
                : "text-muted-foreground hover:bg-muted hover:text-foreground"
            } disabled:opacity-50`}
          >
            <Mic className="size-4" aria-hidden />
          </button>

          {busy ? (
            <Button type="button" variant="outline" size="sm" onClick={onCancel}>
              {labels.cancel}
            </Button>
          ) : (
            <Button
              type="submit"
              size="icon"
              aria-label={labels.send}
              title={labels.send}
              disabled={disabled || !value.trim()}
              className="size-9 shrink-0 rounded-xl"
            >
              <Send className="size-4" aria-hidden />
            </Button>
          )}
        </div>
      </form>

      {voiceNote && (
        <p className="mx-auto mt-1.5 max-w-3xl text-center text-xs text-muted-foreground">
          {voiceNote}
        </p>
      )}

      {exampleHint && examplePrompt && (
        <div className="mx-auto mt-2 flex max-w-3xl justify-center">
          <button
            type="button"
            disabled={busy || disabled}
            onClick={() => setValue(examplePrompt)}
            className="text-center text-xs text-muted-foreground transition-colors hover:text-foreground disabled:opacity-50"
          >
            {exampleHint}
          </button>
        </div>
      )}
    </div>
  );
}
