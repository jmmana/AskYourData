import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  CalendarClock,
  Check,
  CheckCircle2,
  CircleDashed,
  Database,
  Lightbulb,
  Loader2,
  MessageSquare,
  Plus,
  Search,
  ShieldCheck,
  X,
  XCircle,
  Zap,
} from "lucide-react";
import { useMemo, useState } from "react";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { SelectField } from "@/components/ui/select-field";
import { useI18n } from "@/lib/i18n";
import {
  createProvider,
  putRouting,
  testUnsavedProvider,
  type CatalogEntry,
  type Category,
  type ProbeResult,
  type Provider,
  type ProviderInput,
  type Task,
} from "./api";
import { CATEGORIES, TASKS, formatLatency, initialRouting } from "./catalog";
import { ProviderBrandIcon } from "./ProviderBrandIcon";
import { ProviderForm } from "./ProviderForm";

interface ProviderWizardProps {
  catalog: CatalogEntry[];
  providers: Provider[];
  results: Record<string, ProbeResult>;
  testingId: string | null;
  selectedSpec: CatalogEntry | null;
  activeStep: number;
  onStepChange: (step: number) => void;
  onSelectSpec: (spec: CatalogEntry | null) => void;
  onTestProvider: (id: string) => Promise<ProbeResult | undefined>;
}

const STEPS = [
  { id: 1, title: "Conectar proveedores" },
  { id: 2, title: "Asignar tareas" },
  { id: 3, title: "Configurar respaldo" },
  { id: 4, title: "Revisión y prueba" },
] as const;

const TASK_STYLE: Record<Task, { icon: typeof Database; bg: string; fg: string }> = {
  planner: {
    icon: CalendarClock,
    bg: "bg-sky-50 border-sky-200/80 dark:bg-sky-950/40 dark:border-sky-800/60",
    fg: "text-sky-600 dark:text-sky-300",
  },
  sql: {
    icon: Database,
    bg: "bg-rose-50 border-rose-200/80 dark:bg-rose-950/40 dark:border-rose-800/60",
    fg: "text-rose-600 dark:text-rose-300",
  },
  answer: {
    icon: MessageSquare,
    bg: "bg-indigo-50 border-indigo-200/80 dark:bg-indigo-950/40 dark:border-indigo-800/60",
    fg: "text-indigo-600 dark:text-indigo-300",
  },
  suggest: {
    icon: Lightbulb,
    bg: "bg-amber-50 border-amber-200/80 dark:bg-amber-950/40 dark:border-amber-800/60",
    fg: "text-amber-700 dark:text-amber-300",
  },
};

const selectClass =
  "flex h-9 w-full rounded-md border border-input bg-card px-3 py-1 text-sm disabled:opacity-50";

export function ProviderWizard({
  catalog,
  providers,
  results,
  testingId,
  selectedSpec,
  activeStep,
  onStepChange,
  onSelectSpec,
  onTestProvider,
}: ProviderWizardProps) {
  const { t } = useI18n();
  const queryClient = useQueryClient();

  const [categoryFilter, setCategoryFilter] = useState<Category | "all">("all");
  const [catalogSearch, setCatalogSearch] = useState("");
  const [draftTestResult, setDraftTestResult] = useState<ProbeResult | null>(null);
  const [justConnectedName, setJustConnectedName] = useState<string | null>(null);
  const [testingAll, setTestingAll] = useState(false);

  const editable = useMemo(
    () => providers.filter((p) => p.managed_by !== "config"),
    [providers],
  );
  const editableIds = useMemo(() => new Set(editable.map((p) => p.id)), [editable]);
  const defaultProvider = useMemo(
    () => providers.find((p) => p.is_default) ?? providers[0] ?? null,
    [providers],
  );

  const baseRouting = useMemo(() => initialRouting(editable), [editable]);
  const [tasksDraft, setTasksDraft] = useState<Partial<Record<Task, string>> | null>(null);
  const [fallbackDraft, setFallbackDraft] = useState<string[] | null>(null);

  const tasks = useMemo(() => {
    const raw = tasksDraft ?? baseRouting.tasks;
    const clean: Partial<Record<Task, string>> = {};
    for (const [k, v] of Object.entries(raw)) {
      if (v && editableIds.has(v)) clean[k as Task] = v;
    }
    return clean;
  }, [tasksDraft, baseRouting.tasks, editableIds]);

  const fallback = useMemo(() => {
    const raw = fallbackDraft ?? baseRouting.fallback;
    return raw.filter((id) => editableIds.has(id));
  }, [fallbackDraft, baseRouting.fallback, editableIds]);

  const filteredCatalog = useMemo(() => {
    const q = catalogSearch.trim().toLowerCase();
    return catalog.filter((entry) => {
      if (categoryFilter !== "all" && entry.category !== categoryFilter) return false;
      if (!q) return true;
      return (
        entry.label.toLowerCase().includes(q) ||
        entry.kind.toLowerCase().includes(q) ||
        (entry.notes?.toLowerCase().includes(q) ?? false)
      );
    });
  }, [catalog, categoryFilter, catalogSearch]);

  const create = useMutation({
    mutationFn: ({ kind, input }: { kind: string; input: ProviderInput }) =>
      createProvider(kind, input),
    onSuccess: async (created) => {
      await queryClient.invalidateQueries({ queryKey: ["providers"] });
      setDraftTestResult(null);
      setJustConnectedName(created.name);
      onSelectSpec(null);
      onStepChange(2);
    },
  });

  const testDraft = useMutation({
    mutationFn: ({ kind, input }: { kind: string; input: ProviderInput }) =>
      testUnsavedProvider({
        kind,
        model: input.model,
        config: input.config,
        secrets: input.secrets,
      }),
    onSuccess: (result) => setDraftTestResult(result),
    onError: (err) =>
      setDraftTestResult({
        ok: false,
        latency_ms: 0,
        error_kind: "provider_error",
        message: err.message,
      }),
  });

  const saveRouting = useMutation({
    mutationFn: () => putRouting({ tasks, fallback }),
    onSuccess: async () => {
      await queryClient.invalidateQueries({ queryKey: ["providers"] });
      setTasksDraft(null);
      setFallbackDraft(null);
    },
  });

  const nameOf = (id: string) => editable.find((p) => p.id === id)?.name ?? id;
  const availableForFallback = editable.filter((p) => !fallback.includes(p.id));

  function moveFallback(index: number, delta: number) {
    const next = [...fallback];
    [next[index], next[index + delta]] = [next[index + delta]!, next[index]!];
    setFallbackDraft(next);
  }

  async function handleNext() {
    if (activeStep === 2 || activeStep === 3) {
      if (editable.length > 0 && (tasksDraft !== null || fallbackDraft !== null)) {
        await saveRouting.mutateAsync();
      }
      onStepChange(activeStep + 1);
      return;
    }
    if (activeStep === 4) {
      if (editable.length > 0) {
        await saveRouting.mutateAsync();
      }
    } else {
      onStepChange(Math.min(4, activeStep + 1));
    }
  }

  async function handleTestAll() {
    setTestingAll(true);
    try {
      await Promise.allSettled(providers.map((p) => onTestProvider(p.id)));
    } finally {
      setTestingAll(false);
    }
  }

  return (
    <section
      aria-labelledby="wizard-title"
      className="grid gap-4"
    >
      <div className="sr-only">
        <h2 id="wizard-title">{t("providers.wizardTitle")}</h2>
      </div>

      {/* Barra horizontal de 4 pasos */}
      <nav aria-label="Pasos de configuración" className="overflow-hidden rounded-xl border bg-card shadow-2xs">
        <ol className="grid divide-y sm:grid-cols-4 sm:divide-x sm:divide-y-0">
          {STEPS.map((step) => {
            const isCurrent = activeStep === step.id;
            const isDone =
              step.id < activeStep ||
              (step.id === 1 && providers.length > 0 && activeStep > 1);
            return (
              <li key={step.id} className="min-w-0">
                <button
                  type="button"
                  aria-current={isCurrent ? "step" : undefined}
                  onClick={() => onStepChange(step.id)}
                  className={`flex h-full w-full items-center gap-3 px-4 py-3 text-left transition-colors ${
                    isCurrent
                      ? "bg-primary text-primary-foreground"
                      : "hover:bg-muted/50 text-foreground"
                  }`}
                >
                  <span
                    className={`flex size-7 shrink-0 items-center justify-center rounded-full text-xs font-semibold tabular-nums ${
                      isCurrent
                        ? "bg-white text-primary"
                        : isDone
                          ? "bg-primary text-primary-foreground"
                          : "border border-border bg-muted text-muted-foreground"
                    }`}
                  >
                    {isDone && !isCurrent ? <Check className="size-3.5" aria-hidden /> : step.id}
                  </span>
                  <div className="min-w-0">
                    <span className="block truncate text-xs font-semibold sm:text-sm">
                      {step.title}
                    </span>
                    <span
                      className={`block truncate text-[11px] ${
                        isCurrent ? "text-primary-foreground/85" : "text-muted-foreground"
                      }`}
                    >
                      {isCurrent ? "Paso actual" : isDone ? "Listo" : "Siguiente"}
                    </span>
                  </div>
                </button>
              </li>
            );
          })}
        </ol>
      </nav>

      {/* Contenedor principal del paso activo */}
      <div className="grid gap-5 rounded-xl border bg-card p-5 shadow-2xs sm:p-6">
        {justConnectedName && activeStep === 2 && (
          <Alert variant="info" className="flex items-center justify-between gap-2 text-sm">
            <span>
              <strong>{justConnectedName}</strong> se conectó correctamente. Ahora puedes asignarlo a las tareas que prefieras.
            </span>
            <button
              type="button"
              onClick={() => setJustConnectedName(null)}
              aria-label="Cerrar aviso"
              className="text-muted-foreground hover:text-foreground"
            >
              <X className="size-4" />
            </button>
          </Alert>
        )}

        {/* PASO 1: CONECTAR PROVEEDORES */}
        {activeStep === 1 && (
          <div className="grid gap-5">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="grid gap-1">
                <h3 className="text-lg font-semibold tracking-tight">
                  Paso 1: Conecta un proveedor de IA
                </h3>
                <p className="text-sm text-muted-foreground">
                  Elige el servicio que quieres usar (OpenAI, Gemini, Claude, local u otros) e ingresa su clave API.
                </p>
              </div>
              {providers.length > 0 && !selectedSpec && (
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={() => onStepChange(2)}
                >
                  Ya tengo {providers.length} conectado{providers.length === 1 ? "" : "s"} · Ir al paso 2
                  <ArrowRight className="size-3.5" aria-hidden />
                </Button>
              )}
            </div>

            {selectedSpec ? (
              <div className="grid gap-4 rounded-xl border bg-muted/20 p-5">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b pb-3">
                  <div className="flex items-center gap-3">
                    <ProviderBrandIcon kind={selectedSpec.kind} className="size-9" />
                    <div>
                      <h4 className="font-semibold text-foreground">{selectedSpec.label}</h4>
                      <p className="text-xs text-muted-foreground">
                        Completa las credenciales, prueba la conexión y guarda para continuar.
                      </p>
                    </div>
                  </div>
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    onClick={() => {
                      onSelectSpec(null);
                      setDraftTestResult(null);
                    }}
                  >
                    <ArrowLeft className="size-3.5" aria-hidden />
                    Elegir otro proveedor
                  </Button>
                </div>

                <ProviderForm
                  key={selectedSpec.kind}
                  spec={selectedSpec}
                  saving={create.isPending}
                  error={create.error?.message ?? null}
                  testing={testDraft.isPending}
                  testResult={draftTestResult}
                  onSubmit={(input) => create.mutate({ kind: selectedSpec.kind, input })}
                  onTest={(input) => testDraft.mutate({ kind: selectedSpec.kind, input })}
                  onCancel={() => {
                    onSelectSpec(null);
                    setDraftTestResult(null);
                  }}
                />
              </div>
            ) : (
              <div className="grid gap-4">
                {/* Barra de búsqueda y filtro por categoría */}
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div
                    role="tablist"
                    aria-label="Categorías de proveedores"
                    className="flex flex-wrap items-center gap-1 rounded-lg bg-muted p-1"
                  >
                    <button
                      type="button"
                      role="tab"
                      aria-selected={categoryFilter === "all"}
                      onClick={() => setCategoryFilter("all")}
                      className={`whitespace-nowrap rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                        categoryFilter === "all"
                          ? "bg-card text-foreground shadow-2xs"
                          : "text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      {t("providers.allCategories")}
                    </button>
                    {CATEGORIES.map((cat) => (
                      <button
                        key={cat.value}
                        type="button"
                        role="tab"
                        aria-selected={categoryFilter === cat.value}
                        onClick={() => setCategoryFilter(cat.value)}
                        className={`whitespace-nowrap rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                          categoryFilter === cat.value
                            ? "bg-card text-foreground shadow-2xs"
                            : "text-muted-foreground hover:text-foreground"
                        }`}
                      >
                        {cat.label}
                      </button>
                    ))}
                  </div>

                  <div className="relative w-full sm:w-64">
                    <Search
                      aria-hidden
                      className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground"
                    />
                    <Input
                      value={catalogSearch}
                      onChange={(e) => setCatalogSearch(e.target.value)}
                      placeholder={t("providers.searchCatalog")}
                      aria-label={t("providers.searchCatalog")}
                      className="pl-9 text-sm"
                    />
                  </div>
                </div>

                {filteredCatalog.length === 0 ? (
                  <p className="py-6 text-center text-sm text-muted-foreground">
                    No se encontraron proveedores para «{catalogSearch}».
                  </p>
                ) : (
                  <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
                    {filteredCatalog.map((spec) => {
                      const categoryLabel =
                        CATEGORIES.find((c) => c.value === spec.category)?.label ?? spec.category;
                      const alreadyCount = providers.filter((p) => p.kind === spec.kind).length;
                      return (
                        <button
                          key={spec.kind}
                          type="button"
                          onClick={() => {
                            setDraftTestResult(null);
                            onSelectSpec(spec);
                          }}
                          className="group flex items-center gap-3 rounded-xl border bg-background/50 p-3 text-left transition-all hover:border-primary/60 hover:bg-accent/30"
                        >
                          <ProviderBrandIcon kind={spec.kind} className="size-10" />
                          <div className="min-w-0 flex-1">
                            <span className="block truncate text-sm font-medium text-foreground group-hover:text-primary">
                              {spec.label}
                            </span>
                            <span className="block truncate text-xs text-muted-foreground">
                              {categoryLabel}
                              {alreadyCount > 0 ? ` · ${alreadyCount} conectado${alreadyCount === 1 ? "" : "s"}` : ""}
                            </span>
                          </div>
                          <Plus
                            aria-hidden
                            className="size-4 shrink-0 text-muted-foreground transition-transform group-hover:translate-x-0.5 group-hover:text-primary"
                          />
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* PASO 2: ASIGNAR TAREAS */}
        {activeStep === 2 && (
          <div className="grid gap-5">
            <div className="grid gap-1">
              <h3 className="text-lg font-semibold tracking-tight">
                Paso 2: Tareas y asignación
              </h3>
              <p className="text-sm text-muted-foreground">
                Elige qué proveedor atiende cada tarea. Si dejas una tarea en «Predeterminado», responderá{" "}
                <span className="font-medium text-foreground">
                  {defaultProvider?.name ?? "el proveedor predeterminado"}
                </span>
                .
              </p>
            </div>

            {editable.length === 0 ? (
              <div className="rounded-xl border border-dashed p-8 text-center">
                <p className="text-sm text-muted-foreground">
                  Aún no hay proveedores editables para asignar. Conecta uno primero en el Paso 1.
                </p>
                <Button size="sm" className="mt-3" onClick={() => onStepChange(1)}>
                  Ir al Paso 1
                </Button>
              </div>
            ) : (
              <>
                <div className="grid gap-4 sm:grid-cols-2">
                  {TASKS.map((task) => {
                    const style = TASK_STYLE[task.value];
                    const Icon = style.icon;
                    const assignedId = tasks[task.value] ?? "";
                    const targetProvider =
                      editable.find((p) => p.id === assignedId) ?? defaultProvider;
                    const probe = targetProvider ? results[targetProvider.id] : undefined;
                    const isTesting = targetProvider ? testingId === targetProvider.id : false;

                    return (
                      <div
                        key={task.value}
                        className="grid gap-3 rounded-xl border bg-background/40 p-4"
                      >
                        <div className="flex items-start gap-3">
                          <span
                            aria-hidden
                            className={`flex size-9 shrink-0 items-center justify-center rounded-lg border ${style.bg} ${style.fg}`}
                          >
                            <Icon className="size-4" />
                          </span>
                          <div className="min-w-0">
                            <label
                              htmlFor={`wizard-task-${task.value}`}
                              className="block text-sm font-semibold text-foreground"
                            >
                              {task.label}
                            </label>
                            <p className="text-xs text-muted-foreground">{task.help}</p>
                          </div>
                        </div>

                        <SelectField
                          id={`wizard-task-${task.value}`}
                          className={selectClass}
                          value={assignedId}
                          onChange={(e) => {
                            const next = { ...tasks };
                            if (e.target.value) next[task.value] = e.target.value;
                            else delete next[task.value];
                            setTasksDraft(next);
                          }}
                        >
                          <option value="">
                            {defaultProvider
                              ? `Predeterminado (${defaultProvider.name})`
                              : "Predeterminado"}
                          </option>
                          {editable.map((p) => (
                            <option key={p.id} value={p.id}>
                              {p.name}
                            </option>
                          ))}
                        </SelectField>

                        <div className="flex items-center justify-between gap-2 pt-0.5">
                          <div className="min-w-0 text-xs">
                            {isTesting ? (
                              <span className="inline-flex items-center gap-1.5 text-indigo-600 dark:text-indigo-300">
                                <Loader2 className="size-3.5 animate-spin motion-reduce:animate-none" aria-hidden />
                                {t("providers.testing")}
                              </span>
                            ) : !probe ? (
                              <span className="inline-flex items-center gap-1.5 text-muted-foreground">
                                <CircleDashed className="size-3.5" aria-hidden />
                                {t("providers.untested")}
                              </span>
                            ) : probe.ok ? (
                              <span className="inline-flex items-center gap-1.5 font-medium tabular-nums text-emerald-700 dark:text-emerald-400">
                                <CheckCircle2 className="size-3.5" aria-hidden />
                                {t("providers.connected", { latency: formatLatency(probe.latency_ms) })}
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-1.5 font-medium text-destructive">
                                <XCircle className="size-3.5" aria-hidden />
                                {t("providers.withError")}
                              </span>
                            )}
                          </div>
                          {targetProvider && (
                            <Button
                              type="button"
                              variant="outline"
                              size="sm"
                              disabled={isTesting}
                              onClick={() => void onTestProvider(targetProvider.id)}
                              className="h-7 px-2.5 text-xs"
                            >
                              <Zap className="size-3" aria-hidden />
                              {t("providers.testConnection")}
                            </Button>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>

                {/* Vista previa compacta de la cadena de respaldo */}
                <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border bg-muted/25 px-4 py-3 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-semibold text-foreground">Cadena de respaldo:</span>
                    {fallback.length === 0 ? (
                      <span className="text-muted-foreground">Sin respaldo configurado.</span>
                    ) : (
                      <span className="text-muted-foreground">
                        {fallback.map((id, i) => `${i + 1}. ${nameOf(id)}`).join(" → ")}
                      </span>
                    )}
                  </div>
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    onClick={() => onStepChange(3)}
                    className="h-7 text-xs"
                  >
                    Configurar respaldo
                    <ArrowRight className="size-3" aria-hidden />
                  </Button>
                </div>
              </>
            )}
          </div>
        )}

        {/* PASO 3: CONFIGURAR RESPALDO */}
        {activeStep === 3 && (
          <div className="grid gap-5">
            <div className="grid gap-1">
              <h3 className="text-lg font-semibold tracking-tight">
                Paso 3: Cadena de respaldo
              </h3>
              <p className="text-sm text-muted-foreground">
                Define el orden de respaldo automático si el proveedor asignado falla, tarda demasiado o alcanza su cuota.
              </p>
            </div>

            {editable.length === 0 ? (
              <p className="text-sm text-muted-foreground">
                Conecta al menos un proveedor editable para configurar respaldos.
              </p>
            ) : (
              <div className="grid gap-4">
                {/* Flujo visual horizontal */}
                <div className="flex flex-wrap items-center gap-2 rounded-xl border bg-muted/20 p-4">
                  <div className="flex items-center gap-2.5 rounded-lg border bg-card px-3 py-2">
                    <ProviderBrandIcon kind={defaultProvider?.kind ?? "fake"} className="size-7" />
                    <div className="text-xs">
                      <span className="block font-semibold text-foreground">Proveedor principal</span>
                      <span className="text-muted-foreground">
                        {defaultProvider?.name ?? "Sin definir"}
                      </span>
                    </div>
                  </div>

                  {fallback.map((id, index) => {
                    const prov = editable.find((p) => p.id === id);
                    return (
                      <div key={id} className="flex items-center gap-2">
                        <ArrowRight className="size-4 text-muted-foreground" aria-hidden />
                        <div className="flex items-center gap-2.5 rounded-lg border bg-card px-3 py-2">
                          <ProviderBrandIcon kind={prov?.kind ?? "fake"} className="size-7" />
                          <div className="text-xs">
                            <span className="block font-semibold text-foreground">
                              Respaldo {index + 1}
                            </span>
                            <span className="text-muted-foreground">{nameOf(id)}</span>
                          </div>
                        </div>
                      </div>
                    );
                  })}

                  {availableForFallback.length > 0 && (
                    <div className="flex items-center gap-2">
                      <ArrowRight className="size-4 text-muted-foreground" aria-hidden />
                      <div className="rounded-lg border border-dashed px-3 py-2 text-xs text-muted-foreground">
                        + Agregar respaldo abajo
                      </div>
                    </div>
                  )}
                </div>

                {/* Lista ordenable */}
                {fallback.length > 0 && (
                  <ol className="grid gap-2" aria-label="Cadena de respaldo">
                    {fallback.map((id, index) => (
                      <li
                        key={id}
                        className="flex items-center justify-between gap-2 rounded-lg border bg-background/50 px-3 py-2"
                      >
                        <span className="text-sm font-medium tabular-nums">
                          {index + 1}. {nameOf(id)}
                        </span>
                        <span className="flex gap-1">
                          <Button
                            type="button"
                            variant="outline"
                            size="sm"
                            disabled={index === 0}
                            onClick={() => moveFallback(index, -1)}
                            aria-label={`Subir ${nameOf(id)}`}
                          >
                            <ArrowUp aria-hidden />
                          </Button>
                          <Button
                            type="button"
                            variant="outline"
                            size="sm"
                            disabled={index === fallback.length - 1}
                            onClick={() => moveFallback(index, 1)}
                            aria-label={`Bajar ${nameOf(id)}`}
                          >
                            <ArrowDown aria-hidden />
                          </Button>
                          <Button
                            type="button"
                            variant="outline"
                            size="sm"
                            onClick={() =>
                              setFallbackDraft(fallback.filter((item) => item !== id))
                            }
                            aria-label={`Quitar ${nameOf(id)} del respaldo`}
                          >
                            <X aria-hidden />
                          </Button>
                        </span>
                      </li>
                    ))}
                  </ol>
                )}

                {availableForFallback.length > 0 && (
                  <div className="grid max-w-sm gap-1.5">
                    <label htmlFor="wizard-fallback-add" className="text-sm font-medium">
                      Agregar al respaldo
                    </label>
                    <SelectField
                      id="wizard-fallback-add"
                      className={selectClass}
                      value=""
                      onChange={(e) => {
                        if (e.target.value) setFallbackDraft([...fallback, e.target.value]);
                      }}
                    >
                      <option value="">Elige un proveedor…</option>
                      {availableForFallback.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.name}
                        </option>
                      ))}
                    </SelectField>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* PASO 4: REVISIÓN Y PRUEBA */}
        {activeStep === 4 && (
          <div className="grid gap-5">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="grid gap-1">
                <h3 className="text-lg font-semibold tracking-tight">
                  Paso 4: Revisión y prueba final
                </h3>
                <p className="text-sm text-muted-foreground">
                  Verifica que cada tarea tenga el modelo correcto, prueba los proveedores conectados y guarda la asignación.
                </p>
              </div>
              {providers.length > 0 && (
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  disabled={testingAll}
                  onClick={() => void handleTestAll()}
                >
                  {testingAll ? (
                    <Loader2 className="size-3.5 animate-spin motion-reduce:animate-none" aria-hidden />
                  ) : (
                    <Zap className="size-3.5" aria-hidden />
                  )}
                  {testingAll ? "Probando todos…" : "Probar todos los proveedores"}
                </Button>
              )}
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <div className="grid gap-2 rounded-xl border bg-background/40 p-4">
                <h4 className="text-sm font-semibold">Asignación por tarea</h4>
                <dl className="grid gap-1.5 text-xs">
                  {TASKS.map((task) => {
                    const assignedId = tasks[task.value];
                    const label = assignedId
                      ? nameOf(assignedId)
                      : `Predeterminado (${defaultProvider?.name ?? "—"})`;
                    return (
                      <div key={task.value} className="flex items-center justify-between gap-2">
                        <dt className="text-muted-foreground">{task.label}</dt>
                        <dd className="font-medium text-foreground">{label}</dd>
                      </div>
                    );
                  })}
                </dl>
              </div>

              <div className="grid gap-2 rounded-xl border bg-background/40 p-4">
                <h4 className="text-sm font-semibold">Respaldo y disponibilidad</h4>
                <div className="grid gap-1.5 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-muted-foreground">Proveedores conectados</span>
                    <span className="font-mono font-medium tabular-nums text-foreground">
                      {providers.length}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-muted-foreground">Predeterminado</span>
                    <span className="font-medium text-foreground">
                      {defaultProvider?.name ?? "Sin definir"}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-muted-foreground">Cadena de respaldo</span>
                    <span className="font-medium text-foreground">
                      {fallback.length > 0
                        ? fallback.map((id, i) => `${i + 1}. ${nameOf(id)}`).join(" → ")
                        : "Sin respaldo"}
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {saveRouting.isError && (
          <Alert variant="error" className="text-sm">
            {saveRouting.error.message}
          </Alert>
        )}
        {saveRouting.isSuccess && (
          <Alert variant="info" className="flex items-center gap-2 text-sm">
            <ShieldCheck className="size-4 shrink-0 text-emerald-600" aria-hidden />
            <span>Asignación guardada.</span>
          </Alert>
        )}

        {/* Pie del wizard (se oculta mientras está abierto el formulario de creación en el Paso 1) */}
        {!(activeStep === 1 && selectedSpec !== null) && (
          <div className="flex flex-wrap items-center justify-between gap-3 border-t pt-4">
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={activeStep === 1}
              onClick={() => onStepChange(Math.max(1, activeStep - 1))}
            >
              <ArrowLeft className="size-3.5" aria-hidden />
              Anterior
            </Button>

            <div className="flex items-center" aria-label="Progreso de pasos">
              {STEPS.map((s) => (
                // Área pulsable de 24 px (WCAG 2.2 target-size); el punto visible sigue siendo pequeño.
                <button
                  key={s.id}
                  type="button"
                  onClick={() => onStepChange(s.id)}
                  aria-label={`Ir al paso ${s.id}: ${s.title}`}
                  aria-current={s.id === activeStep ? "step" : undefined}
                  className="flex size-6 items-center justify-center rounded-full"
                >
                  <span
                    aria-hidden
                    className={`size-2.5 rounded-full transition-colors ${
                      s.id === activeStep
                        ? "bg-primary"
                        : "bg-muted-foreground/30 hover:bg-muted-foreground/60"
                    }`}
                  />
                </button>
              ))}
            </div>

            {activeStep === 1 ? (
              <Button
                type="button"
                size="sm"
                disabled={providers.length === 0}
                onClick={() => onStepChange(2)}
              >
                Siguiente: Asignar tareas
                <ArrowRight className="size-3.5" aria-hidden />
              </Button>
            ) : activeStep === 4 ? (
              <Button
                type="button"
                size="sm"
                disabled={saveRouting.isPending || editable.length === 0}
                onClick={() => saveRouting.mutate()}
              >
                {saveRouting.isPending ? "Guardando…" : "Guardar asignación"}
              </Button>
            ) : (
              <Button
                type="button"
                size="sm"
                disabled={saveRouting.isPending}
                onClick={() => void handleNext()}
              >
                {saveRouting.isPending ? "Guardando…" : "Guardar y continuar"}
                <ArrowRight className="size-3.5" aria-hidden />
              </Button>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
