import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  BarChart2,
  Database,
  FileText,
  GitFork,
  Maximize2,
  MessageSquare,
  Minimize2,
  PanelLeftOpen,
  Receipt,
  TrendingUp,
} from "lucide-react";
import { lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { UIEvent } from "react";
import { SchemaFlowDiagram } from "@/components/SchemaFlowDiagram";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { SelectField } from "@/components/ui/select-field";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetTitle,
  SheetTrigger,
} from "@/components/ui/sheet";
import { useAuth } from "@/features/auth/AuthProvider";
import { listDatasources } from "@/features/datasources/api";
import { DemoOnboarding } from "@/features/demos/DemoOnboarding";
import { listDemos } from "@/features/demos/api";
import { PRIVACY_LEVELS, privacyLabel } from "@/features/datasources/catalog";
import { listProviders } from "@/features/providers/api";
import { useI18n, type TranslationKey } from "@/lib/i18n";
import {
  cancelTurnOnServer,
  getConversation,
  getMetrics,
  getSemanticChatContext,
  rateAnswer,
  saveQuestion,
  saveSemanticDiagramAnnotations,
} from "./api";
import type { Rating, SavedQuestion } from "./api";
import { Composer } from "./Composer";
import { AnswerRating } from "./AnswerRating";
import { Exchange } from "./Exchange";
import type { ResultFormat } from "./Exchange";
import { CONVERSATIONS_KEY, SAVED_QUESTIONS_KEY } from "./queryKeys";
import { SaveQuestion } from "./SaveQuestion";
import { messagesFromStored, fullQuestion, ratingsFromStored, requestedViews } from "./rebuild";
import type { Message } from "./rebuild";
import { Sidebar } from "./Sidebar";
import { QUESTION_BANK_DEMO_ID, buildQuestionBank, buildSuggestions } from "./suggestions";
import { useTurn } from "./useTurn";

// Pestañas del diagrama de la consulta: React Flow se carga al abrirlas.
const SqlTabs = lazy(() => import("./SqlTabs").then((module) => ({ default: module.SqlTabs })));

/** Distancia (px) al final desde la que se considera que la persona sigue «abajo». */
const STICK_THRESHOLD = 48;
const HISTORY_STORAGE_KEY = "askyourdata.historyCollapsed";

const selectClass =
  "h-8 rounded-md border border-input bg-card px-2.5 text-xs font-medium text-foreground shadow-2xs";

function readHistoryCollapsed(): boolean {
  try {
    return window.localStorage.getItem(HISTORY_STORAGE_KEY) === "true";
  } catch {
    return false;
  }
}

function pickSuggestionMeta(text: string, idx: number): {
  Icon: typeof BarChart2;
  catKey: TranslationKey;
} {
  const lower = text.toLowerCase();
  if (lower.includes("iva") || lower.includes("impuesto") || lower.includes("tax")) {
    return { Icon: Receipt, catKey: "chat.suggestionCat.taxes" };
  }
  if (lower.includes("factura") || lower.includes("número") || lower.includes("invoice") || lower.includes("count")) {
    return { Icon: FileText, catKey: "chat.suggestionCat.volume" };
  }
  if (lower.includes("ticket") || lower.includes("promedio") || lower.includes("avg")) {
    return { Icon: TrendingUp, catKey: "chat.suggestionCat.metrics" };
  }
  if (idx === 1) return { Icon: Receipt, catKey: "chat.suggestionCat.taxes" };
  if (idx === 2) return { Icon: FileText, catKey: "chat.suggestionCat.volume" };
  if (idx === 3) return { Icon: TrendingUp, catKey: "chat.suggestionCat.metrics" };
  return { Icon: BarChart2, catKey: "chat.suggestionCat.sales" };
}

export function ChatPage() {
  const { user } = useAuth();
  const { locale, t } = useI18n();
  const isAdmin = user?.is_admin ?? false;
  const queryClient = useQueryClient();
  const { state, send, cancel, retry, reset } = useTurn();
  const [history, setHistory] = useState<Message[]>([]);
  const [question, setQuestion] = useState<string | null>(null);
  /** Valoraciones por turno: aquí y no en cada respuesta, que se vuelve a montar al preguntar más. */
  const [ratings, setRatings] = useState<Record<string, Rating>>({});
  /** Respuestas cuya pregunta se guardó en esta visita, por turno. */
  const [savedTurns, setSavedTurns] = useState<ReadonlySet<string>>(new Set());
  /** Conversación abierta desde la barra lateral (los turnos nuevos usan `state.conversationId`). */
  const [openedId, setOpenedId] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  // `?fuente=<id>`: al conectar una base se llega aquí con ella elegida.
  const [datasourceId, setDatasourceId] = useState(
    () => new URLSearchParams(window.location.search).get("fuente") ?? "",
  );
  const [providerId, setProviderId] = useState("");
  const [role, setRole] = useState("");
  /** Menú de conversaciones en pantallas estrechas, donde la barra lateral no cabe. */
  const [historyOpen, setHistoryOpen] = useState(false);
  /** Estado contraído del histórico en escritorio (`lg`+). */
  const [historyCollapsed, setHistoryCollapsed] = useState<boolean>(readHistoryCollapsed);
  const [diagramOpen, setDiagramOpen] = useState(false);
  const [diagramFullscreen, setDiagramFullscreen] = useState(false);

  const toggleHistoryCollapsed = useCallback(() => {
    setHistoryCollapsed((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem(HISTORY_STORAGE_KEY, String(next));
      } catch {
        // Ignorar errores de almacenamiento.
      }
      return next;
    });
  }, []);

  const datasources = useQuery({ queryKey: ["datasources"], queryFn: listDatasources });
  const providers = useQuery({ queryKey: ["providers"], queryFn: listProviders });
  const sources = Array.isArray(datasources.data) ? datasources.data : [];
  const models = Array.isArray(providers.data) ? providers.data : [];
  const selectedSource = datasourceId || sources[0]?.id || "";
  const currentSource = sources.find((source) => source.id === selectedSource);
  const metrics = useQuery({
    queryKey: ["chat-metrics", selectedSource],
    queryFn: () => getMetrics(selectedSource),
    enabled: selectedSource !== "",
  });
  const semanticContext = useQuery({
    queryKey: ["chat-semantic", selectedSource],
    queryFn: () => getSemanticChatContext(selectedSource),
    enabled: selectedSource !== "" && isAdmin,
  });

  // El banco de preguntas solo aplica a la demo de ventas: se decide con el `datasource_id` que
  // devuelve `GET /demos`, no con el nombre de la fuente. Ese endpoint es de administración;
  // sin permiso (o si falla) no se ofrece el banco y no se muestra ningún error.
  const demos = useQuery({ queryKey: ["demos"], queryFn: listDemos, enabled: isAdmin });
  const bankDatasourceId = Array.isArray(demos.data)
    ? (demos.data.find((demo) => demo.id === QUESTION_BANK_DEMO_ID)?.datasource_id ?? null)
    : null;

  const busy = state.status === "streaming";
  const suggestions = buildSuggestions(metrics.data ?? [], 4, locale);
  const questionBank =
    selectedSource !== "" && selectedSource === bankDatasourceId ? buildQuestionBank(locale) : [];
  const format: ResultFormat = {
    locale: semanticContext.data?.format.locale,
    currency: semanticContext.data?.format.currency,
    metricLabels: Object.fromEntries((metrics.data ?? []).map((m) => [m.name, m.label])),
  };
  const roles = semanticContext.data?.roles ?? [];
  const schemaTables = semanticContext.data?.tables ?? [];
  const schemaRelationships = semanticContext.data?.relationships ?? [];
  const tableNamesList =
    schemaTables.length > 0
      ? schemaTables.slice(0, 4).map((tbl) => tbl.name).join(", ")
      : currentSource?.name ?? t("chat.schemaEmpty");

  const ask = useCallback(
    (message: string) => {
      if (!selectedSource) return;
      if (question !== null) setHistory((items) => [...items, { question, turn: state }]);
      setQuestion(message);
      void send({
        conversation_id: state.conversationId ?? openedId,
        datasource_id: selectedSource,
        message,
        provider_override: providerId || null,
        view_as: isAdmin && role ? { role } : null,
      });
    },
    [selectedSource, question, state, send, providerId, isAdmin, role, openedId],
  );

  const newConversation = useCallback(() => {
    reset();
    setHistory([]);
    setQuestion(null);
    setOpenedId(null);
    setLoadError(null);
  }, [reset]);

  /** Repite una pregunta guardada en una conversación nueva, con su fuente y sin IA. */
  const runSaved = useCallback(
    (saved: SavedQuestion) => {
      newConversation();
      setDatasourceId(saved.datasource_id);
      setQuestion(saved.name);
      void send({
        conversation_id: null,
        datasource_id: saved.datasource_id,
        message: saved.name,
        saved_question_id: saved.id,
        // Los roles son de cada fuente: el elegido solo vale si es la misma.
        view_as: isAdmin && role && saved.datasource_id === selectedSource ? { role } : null,
      });
    },
    [newConversation, send, isAdmin, role, selectedSource],
  );

  const openConversation = useCallback(
    async (id: string) => {
      try {
        const detail = await getConversation(id);
        reset();
        setHistory(messagesFromStored(detail.messages));
        setRatings(ratingsFromStored(detail.messages));
        setQuestion(null);
        setOpenedId(id);
        setLoadError(null);
        setDatasourceId(detail.datasource_id);
      } catch (error) {
        setLoadError(error instanceof Error ? error.message : t("chat.openError"));
      }
    },
    [reset, t],
  );

  // Ctrl/⌘+K abre una conversación nueva.
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        newConversation();
      }
    }
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [newConversation]);

  // Un turno terminado crea o actualiza la conversación: refresca la barra lateral.
  useEffect(() => {
    if (state.status === "completed" || state.status === "clarifying") {
      void queryClient.invalidateQueries({ queryKey: CONVERSATIONS_KEY });
    }
  }, [state.status, queryClient]);

  const stop = useCallback(() => {
    if (state.turnId) void cancelTurnOnServer(state.turnId);
    cancel();
  }, [state.turnId, cancel]);

  // Desplazamiento automático: se detiene si la persona sube a leer y se reanuda al volver abajo.
  const scroller = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  function onScroll(event: UIEvent<HTMLDivElement>) {
    const el = event.currentTarget;
    stick.current = el.scrollHeight - el.scrollTop - el.clientHeight <= STICK_THRESHOLD;
  }
  useEffect(() => {
    const el = scroller.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [state, history, question]);

  // La vista pedida se resuelve con toda la conversación: puede venir de antes de las aclaraciones.
  const views = useMemo(
    () => requestedViews(question === null ? history : [...history, { question, turn: state }]),
    [history, question, state],
  );

  const exchanges = question === null ? history : [...history, { question, turn: state }];

  /** Pie de una respuesta: valorarla y, si trajo datos, guardar la pregunta. */
  function footerFor(index: number) {
    const { status, turnId, conversationId, answer, result } = exchanges[index].turn;
    if (status !== "completed" || !turnId || !conversationId || !answer) return null;
    return (
      <div className="flex flex-wrap items-start gap-x-3 gap-y-2">
        <AnswerRating
          rating={ratings[turnId] ?? { value: null, comment: null }}
          onRate={async (rating) => {
            await rateAnswer(conversationId, turnId, rating);
            setRatings((current) => ({ ...current, [turnId]: rating }));
          }}
        />
        {result && (
          <SaveQuestion
            key={turnId}
            suggestedName={fullQuestion(exchanges, index)}
            saved={savedTurns.has(turnId)}
            onSave={async (name) => {
              await saveQuestion(conversationId, turnId, name);
              setSavedTurns((current) => new Set(current).add(turnId));
              void queryClient.invalidateQueries({ queryKey: SAVED_QUESTIONS_KEY });
            }}
          />
        )}
      </div>
    );
  }

  const empty = question === null && history.length === 0;
  const privacyKey = currentSource?.privacy
    ? (`chat.privacy.${currentSource.privacy}` as TranslationKey)
    : null;
  const currentPrivacyText = currentSource?.privacy
    ? privacyKey
      ? t(privacyKey)
      : privacyLabel(currentSource.privacy)
    : "";

  if (isAdmin && datasources.isSuccess && sources.length === 0) {
    return <DemoOnboarding onLoaded={setDatasourceId} />;
  }
  if (!isAdmin && datasources.isSuccess && sources.length === 0) {
    return (
      <div className="mx-auto flex max-w-md flex-col items-center gap-3 py-16 text-center">
        <Database className="size-10 text-muted-foreground" aria-hidden />
        <h1 className="font-medium">{t("chat.noAccess")}</h1>
        <p className="text-sm text-muted-foreground">{t("chat.noAccessDesc")}</p>
      </div>
    );
  }

  return (
    <div className="-m-4 flex h-[calc(100dvh-4rem)] min-h-0 md:-m-6 md:h-dvh">
      <Sidebar
        activeId={state.conversationId ?? openedId}
        collapsed={historyCollapsed}
        onCollapse={toggleHistoryCollapsed}
        onSelect={(id) => void openConversation(id)}
        onNew={newConversation}
        onRunSaved={runSaved}
        onDeleted={(id) => {
          if ((state.conversationId ?? openedId) === id) newConversation();
        }}
      />
      <div className="flex min-w-0 flex-1 flex-col bg-background">
        <h1 className="sr-only">{t("chat.title")}</h1>
        <header className="flex flex-wrap items-center gap-2.5 border-b bg-card/60 px-4 py-2">
          {historyCollapsed && (
            <Button
              type="button"
              variant="outline"
              size="sm"
              className="hidden h-8 lg:inline-flex"
              aria-label={t("chat.showHistory")}
              title={t("chat.showHistory")}
              onClick={toggleHistoryCollapsed}
            >
              <PanelLeftOpen className="size-4" aria-hidden /> {t("chat.conversations")}
            </Button>
          )}
          <Sheet open={historyOpen} onOpenChange={setHistoryOpen}>
            <SheetTrigger asChild>
              <Button variant="outline" size="sm" className="h-8 lg:hidden">
                <MessageSquare aria-hidden /> {t("chat.conversations")}
              </Button>
            </SheetTrigger>
            <SheetContent side="left" className="p-0 pt-12">
              <SheetTitle className="sr-only">{t("chat.conversations")}</SheetTitle>
              <SheetDescription className="sr-only">{t("chat.conversationsDesc")}</SheetDescription>
              <Sidebar
                variant="sheet"
                activeId={state.conversationId ?? openedId}
                onSelect={(id) => {
                  setHistoryOpen(false);
                  void openConversation(id);
                }}
                onNew={() => {
                  setHistoryOpen(false);
                  newConversation();
                }}
                onRunSaved={(saved) => {
                  setHistoryOpen(false);
                  runSaved(saved);
                }}
                onDeleted={(id) => {
                  if ((state.conversationId ?? openedId) === id) newConversation();
                }}
              />
            </SheetContent>
          </Sheet>

          <div className="flex items-center gap-1.5">
            <Database className="size-3.5 text-muted-foreground" aria-hidden />
            <SelectField
              aria-label={t("chat.datasource")}
              className={selectClass}
              value={selectedSource}
              onChange={(event) => setDatasourceId(event.target.value)}
            >
              {sources.map((source) => (
                <option key={source.id} value={source.id}>
                  {source.name}
                </option>
              ))}
            </SelectField>
          </div>

          {currentSource?.privacy && (
            <span
              data-testid="privacy-level"
              title={PRIVACY_LEVELS.find((p) => p.value === currentSource.privacy)?.help}
              className="rounded-md border bg-muted/60 px-2.5 py-1 text-xs text-muted-foreground"
            >
              {t("chat.privacy", { label: currentPrivacyText })}
            </span>
          )}

          <div className="flex items-center gap-1.5">
            <GitFork className="size-3.5 text-muted-foreground" aria-hidden />
            <SelectField
              aria-label={t("chat.model")}
              className={selectClass}
              value={providerId}
              onChange={(event) => setProviderId(event.target.value)}
            >
              <option value="">{t("chat.defaultModel")}</option>
              {models.map((provider) => (
                <option key={provider.id} value={provider.id}>
                  {provider.model}
                </option>
              ))}
            </SelectField>
          </div>

          {isAdmin && (
            <SelectField
              aria-label={t("chat.role")}
              className={selectClass}
              value={role}
              onChange={(event) => setRole(event.target.value)}
            >
              <option value="">{t("chat.myRole")}</option>
              {roles.map((name) => (
                <option key={name} value={name}>
                  {t("chat.roleNamed", { name })}
                </option>
              ))}
            </SelectField>
          )}
        </header>

        {loadError && (
          <Alert variant="error" className="px-4 py-2 text-sm">
            {loadError}
          </Alert>
        )}

        <div ref={scroller} onScroll={onScroll} className="min-h-0 flex-1 overflow-y-auto px-4 py-6">
          {empty ? (
            <section className="mx-auto flex h-full max-w-2xl flex-col items-center justify-center py-6 text-center">
              <div className="mb-4 flex size-12 items-center justify-center rounded-xl bg-gradient-to-br from-[#4F46E5] to-[#2563EB] text-white shadow-md">
                <MessageSquare className="size-6" aria-hidden />
              </div>

              <h2 className="text-2xl font-bold tracking-tight text-foreground">
                {t("chat.emptyHeading")}
              </h2>
              <p className="mt-1.5 text-sm text-muted-foreground">
                {t("chat.emptySubheading")}
              </p>

              <ul
                className="mt-6 grid w-full grid-cols-1 gap-3 sm:grid-cols-2"
                aria-label={t("chat.suggestedQuestions")}
              >
                {suggestions.map((text, idx) => {
                  const { Icon, catKey } = pickSuggestionMeta(text, idx);
                  return (
                    <li key={text}>
                      <button
                        type="button"
                        disabled={!selectedSource || busy}
                        onClick={() => ask(text)}
                        className="flex w-full items-center gap-3 rounded-xl border bg-card p-3.5 text-left shadow-2xs transition-all hover:border-indigo-300 hover:shadow-sm disabled:opacity-50 dark:hover:border-indigo-700"
                      >
                        <span className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-muted text-indigo-600 dark:text-cyan-400">
                          <Icon className="size-4" aria-hidden />
                        </span>
                        <span className="min-w-0 flex-1">
                          <span className="block truncate text-sm font-medium text-foreground">
                            {text}
                          </span>
                          <span className="block text-xs text-muted-foreground">
                            {t(catKey)}
                          </span>
                        </span>
                      </button>
                    </li>
                  );
                })}
              </ul>

              {questionBank.length > 0 && (
                <div className="mt-4 flex w-full flex-col items-center gap-2">
                  <p className="text-xs font-medium text-muted-foreground">
                    {t("chat.questionBankTitle")}
                  </p>
                  <div className="flex flex-wrap justify-center gap-1.5">
                    {questionBank.slice(0, 5).map((item) => (
                      <button
                        key={item.id}
                        type="button"
                        disabled={!selectedSource || busy}
                        onClick={() => ask(item.prompt)}
                        title={item.description}
                        className="rounded-lg border bg-card/80 px-2.5 py-1.5 text-xs font-medium text-foreground shadow-2xs transition-colors hover:border-indigo-300 hover:bg-muted/50 disabled:opacity-50"
                      >
                        {item.title}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Conector curvo punteado hacia las tablas del esquema conectado */}
              <div className="mt-5 flex flex-col items-center">
                <svg width="160" height="24" viewBox="0 0 160 24" className="text-border" aria-hidden>
                  <path
                    d="M 8 2 C 8 14, 72 8, 80 22 C 88 8, 152 14, 152 2"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.5"
                    strokeDasharray="4 4"
                  />
                </svg>

                <button
                  type="button"
                  onClick={() => setDiagramOpen(true)}
                  className="mt-1 inline-flex items-center gap-3 rounded-xl border border-transparent px-3 py-2 text-left transition-colors hover:border-border hover:bg-card"
                >
                  <span className="flex size-9 shrink-0 items-center justify-center rounded-lg border bg-card text-muted-foreground shadow-2xs">
                    <Database className="size-4" aria-hidden />
                  </span>
                  <span>
                    <span className="block text-xs font-semibold text-foreground">
                      {t("chat.schemaTablesLabel")}
                    </span>
                    <span className="block text-xs text-muted-foreground">
                      {tableNamesList}
                    </span>
                  </span>
                </button>
              </div>
            </section>
          ) : (
            <div className="mx-auto flex max-w-3xl flex-col gap-6">
              {history.map((message, index) => (
                <Exchange
                  key={index}
                  question={message.question}
                  turn={message.turn}
                  format={format}
                  requestedView={views[index]}
                  diagramTabs={SqlTabs}
                  footer={footerFor(index)}
                />
              ))}
              {question !== null && (
                <Exchange
                  question={question}
                  turn={state}
                  onOption={ask}
                  onRetry={retry}
                  format={format}
                  thinkingLabel={t("chat.thinking")}
                  requestedView={views[history.length]}
                  diagramTabs={SqlTabs}
                  footer={footerFor(history.length)}
                  live
                />
              )}
            </div>
          )}
        </div>

        <Composer
          busy={busy}
          disabled={!selectedSource}
          locale={locale}
          labels={{
            question: t("chat.question"),
            placeholder: t("chat.placeholder"),
            send: t("chat.send"),
            cancel: t("chat.cancel"),
          }}
          questionBank={questionBank}
          questionBankLabel={t("chat.questionBankButton")}
          questionBankTitle={t("chat.questionBankTitle")}
          questionBankHint={t("chat.questionBankHint")}
          questionBankCloseLabel={t("chat.questionBankClose")}
          newLabel={t("chat.newConversation")}
          diagramLabel={t("chat.diagramButton")}
          schemaLabel={t("chat.schemaTablesLabel")}
          voiceLabel={t("chat.voiceInput")}
          voiceUnsupportedLabel={t("chat.voiceUnsupported")}
          exampleHint={t("chat.exampleHint")}
          examplePrompt={t("chat.examplePrompt")}
          onNew={newConversation}
          onOpenDiagram={() => setDiagramOpen(true)}
          onSend={ask}
          onCancel={stop}
        />
      </div>

      {/* Modal amplio / pantalla completa con diagrama ER interactivo estilo React Flow */}
      <Dialog
        open={diagramOpen}
        onOpenChange={(open) => {
          setDiagramOpen(open);
          if (!open) setDiagramFullscreen(false);
        }}
      >
        <DialogContent
          className={
            diagramFullscreen
              ? "left-0 top-0 flex h-dvh w-screen max-w-none translate-x-0 translate-y-0 flex-col gap-0 overflow-hidden rounded-none border-0 p-0"
              : "flex h-[90vh] w-[96vw] max-w-[1640px] flex-col gap-0 overflow-hidden p-0"
          }
        >
          <div className="flex shrink-0 items-center justify-between gap-4 border-b bg-card px-5 py-3 pr-12">
            <DialogHeader className="min-w-0 gap-0.5">
              <div className="flex flex-wrap items-center gap-2.5">
                <GitFork className="size-4 shrink-0 text-[#4F46E5] dark:text-cyan-400" aria-hidden />
                <DialogTitle className="text-base">{t("chat.diagramTitle")}</DialogTitle>
                {schemaTables.length > 0 && (
                  <span className="text-xs text-muted-foreground">
                    · {t("chat.diagramStats", {
                      tables: schemaTables.length,
                      relations: schemaRelationships.length,
                    })}
                  </span>
                )}
              </div>
              <DialogDescription className="truncate text-xs">
                {t("chat.diagramDesc")}
              </DialogDescription>
            </DialogHeader>

            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => setDiagramFullscreen((prev) => !prev)}
              className="h-8 gap-1.5 whitespace-nowrap shrink-0"
            >
              {diagramFullscreen ? (
                <>
                  <Minimize2 className="size-3.5" aria-hidden />
                  <span>{t("chat.diagramExitFullscreen")}</span>
                </>
              ) : (
                <>
                  <Maximize2 className="size-3.5" aria-hidden />
                  <span>{t("chat.diagramFullscreen")}</span>
                </>
              )}
            </Button>
          </div>

          <div className="min-h-0 flex-1 overflow-hidden bg-background">
            {schemaTables.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center gap-2 p-6 text-center">
                <Database className="size-8 text-muted-foreground/60" aria-hidden />
                <p className="text-sm text-muted-foreground">{t("chat.diagramEmpty")}</p>
              </div>
            ) : (
              <SchemaFlowDiagram
                tables={schemaTables}
                relationships={schemaRelationships}
                storageKey={selectedSource || undefined}
                onSaveTableAnnotations={
                  isAdmin
                    ? async (payload) => {
                        if (!selectedSource) return;
                        await saveSemanticDiagramAnnotations(selectedSource, payload);
                        void queryClient.invalidateQueries({
                          queryKey: ["chat-semantic", selectedSource],
                        });
                        void queryClient.invalidateQueries({
                          queryKey: ["semantic", selectedSource],
                        });
                      }
                    : undefined
                }
                onAskTable={(tableName) => {
                  setDiagramOpen(false);
                  setDiagramFullscreen(false);
                  ask(t("chat.diagramAskPrompt", { table: tableName }));
                }}
              />
            )}
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}
