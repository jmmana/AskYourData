import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { Alert } from "@/components/ui/alert";
import { useAuth } from "@/features/auth/AuthProvider";
import { useI18n } from "@/lib/i18n";
import {
  deleteProvider,
  getCatalog,
  listProviders,
  testSavedProvider,
  type CatalogEntry,
  type ProbeResult,
  type Provider,
} from "./api";
import { ConnectedProvidersTable } from "./ConnectedProvidersTable";
import { ProviderSheet } from "./ProviderSheet";
import { ProviderWizard } from "./ProviderWizard";

type Editing = { spec: CatalogEntry; provider?: Provider } | null;

export function ProvidersPage() {
  const { user } = useAuth();
  const { t } = useI18n();
  const queryClient = useQueryClient();
  const isAdmin = user?.is_admin ?? false;

  const [editing, setEditing] = useState<Editing>(null);
  const [wizardStep, setWizardStep] = useState(1);
  const [selectedSpec, setSelectedSpec] = useState<CatalogEntry | null>(null);
  // La API no guarda el resultado de la última prueba: se conserva mientras la página está abierta.
  const [results, setResults] = useState<Record<string, ProbeResult>>({});
  const [testingId, setTestingId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const wizardRef = useRef<HTMLDivElement | null>(null);

  const catalogQuery = useQuery({ queryKey: ["providers", "catalog"], queryFn: getCatalog });
  const providersQuery = useQuery({ queryKey: ["providers"], queryFn: listProviders });

  const test = useMutation({
    mutationFn: (id: string) => testSavedProvider(id),
    onMutate: (id) => setTestingId(id),
    onSuccess: (result, id) => setResults((current) => ({ ...current, [id]: result })),
    onError: (error, id) =>
      setResults((current) => ({
        ...current,
        [id]: { ok: false, latency_ms: 0, error_kind: "provider_error", message: error.message },
      })),
    onSettled: () => setTestingId(null),
  });

  const remove = useMutation({
    mutationFn: (id: string) => deleteProvider(id),
    onMutate: (id) => setDeletingId(id),
    onSuccess: async () => {
      await queryClient.invalidateQueries({ queryKey: ["providers"] });
    },
    onSettled: () => setDeletingId(null),
  });

  const catalog = catalogQuery.data ?? [];
  const providers = providersQuery.data ?? [];
  const specOf = (kind: string) => catalog.find((c) => c.kind === kind);

  function handleEdit(provider: Provider) {
    const spec = specOf(provider.kind);
    if (spec) setEditing({ spec, provider });
  }

  function handleStartWizard() {
    setWizardStep(1);
    setSelectedSpec(null);
    wizardRef.current?.scrollIntoView?.({ behavior: "smooth", block: "start" });
  }

  async function handleTestProvider(id: string): Promise<ProbeResult | undefined> {
    try {
      return await test.mutateAsync(id);
    } catch {
      return undefined;
    }
  }

  return (
    <section className="mx-auto grid max-w-6xl gap-6">
      <header className="grid gap-1">
        <h1 className="text-2xl font-semibold tracking-tight">{t("providers.title")}</h1>
        <p className="text-muted-foreground">{t("providers.subtitle")}</p>
      </header>

      {(providersQuery.isPending || catalogQuery.isPending) && (
        <p className="text-muted-foreground">{t("providers.loading")}</p>
      )}
      {(providersQuery.isError || catalogQuery.isError) && (
        <Alert variant="error">{t("providers.loadError")}</Alert>
      )}

      {isAdmin && providersQuery.isSuccess && catalogQuery.isSuccess && (
        <div ref={wizardRef}>
          <ProviderWizard
            catalog={catalog}
            providers={providers}
            results={results}
            testingId={testingId}
            selectedSpec={selectedSpec}
            activeStep={wizardStep}
            onStepChange={setWizardStep}
            onSelectSpec={setSelectedSpec}
            onTestProvider={handleTestProvider}
          />
        </div>
      )}

      {providersQuery.isSuccess && (
        <ConnectedProvidersTable
          providers={providers}
          catalog={catalog}
          results={results}
          testingId={testingId}
          deletingId={deletingId}
          isAdmin={isAdmin}
          onTest={(id) => test.mutate(id)}
          onEdit={handleEdit}
          onDelete={(id) => remove.mutate(id)}
          onStartWizard={handleStartWizard}
        />
      )}

      {editing && (
        <ProviderSheet
          key={editing.provider?.id ?? editing.spec.kind}
          spec={editing.spec}
          provider={editing.provider}
          onTested={(id, result) => setResults((current) => ({ ...current, [id]: result }))}
          onClose={() => setEditing(null)}
        />
      )}
    </section>
  );
}
