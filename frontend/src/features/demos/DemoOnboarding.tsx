import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Database, Loader2, WifiOff } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { useI18n } from "@/lib/i18n";
import { listDemos, loadDemo } from "./api";

/** Pantalla de primer uso: la persona administradora elige si carga una demo. */
export function DemoOnboarding({ onLoaded }: { onLoaded: (datasourceId: string) => void }) {
  const { t } = useI18n();
  const queryClient = useQueryClient();
  const [pending, setPending] = useState<string | null>(null);
  const demos = useQuery({ queryKey: ["demos"], queryFn: listDemos });
  const load = useMutation({
    mutationFn: (id: string) => loadDemo(id),
    onMutate: (id) => setPending(id),
    onSuccess: async ({ datasource_id }) => {
      await queryClient.invalidateQueries({ queryKey: ["datasources"] });
      await queryClient.invalidateQueries({ queryKey: ["demos"] });
      onLoaded(datasource_id);
    },
  });
  const busy = load.isPending;

  return (
    <section
      aria-labelledby="demo-title"
      className="mx-auto flex max-w-3xl flex-col gap-6 py-12 text-center"
    >
      <div className="flex flex-col items-center gap-3">
        <div className="flex size-12 items-center justify-center rounded-xl bg-accent text-accent-foreground">
          <Database className="size-6" aria-hidden />
        </div>
        <h1 id="demo-title" className="text-2xl font-semibold tracking-tight">
          {t("demo.title")}
        </h1>
        <p className="text-muted-foreground">{t("demo.subtitle")}</p>
      </div>

      {demos.isPending && (
        <p role="status" className="text-sm text-muted-foreground">
          {t("demo.loading")}
        </p>
      )}
      {demos.isError && (
        <Alert variant="errorBox" as="div" className="text-left">
          {t("demo.listError")}{" "}
          <Button type="button" variant="outline" size="sm" onClick={() => void demos.refetch()}>
            {t("demo.retry")}
          </Button>
        </Alert>
      )}

      {Array.isArray(demos.data) && (
        <ul className="grid gap-4 text-left sm:grid-cols-2" aria-busy={busy}>
          {demos.data.map((demo) => {
            const isThis = busy && pending === demo.id;
            return (
              <li
                key={demo.id}
                aria-label={demo.name}
                className="flex flex-col gap-3 rounded-xl border bg-card p-4 text-card-foreground"
              >
                <h2 className="text-base font-semibold">{demo.name}</h2>
                <p className="text-sm text-muted-foreground">{demo.description}</p>
                <dl className="grid grid-cols-3 gap-2 text-xs">
                  <div>
                    <dt className="text-muted-foreground">{t("demo.tables")}</dt>
                    <dd className="font-medium">{demo.tables}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">{t("demo.size")}</dt>
                    <dd className="font-medium">{t("demo.sizeValue", { mb: demo.approx_size_mb })}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">{t("demo.duration")}</dt>
                    <dd className="font-medium">
                      {t("demo.durationValue", { s: demo.approx_seconds })}
                    </dd>
                  </div>
                </dl>
                <p className="flex items-center gap-1.5 text-xs text-muted-foreground">
                  <WifiOff className="size-3.5 shrink-0" aria-hidden />
                  {demo.uses_internet ? t("demo.usesInternet") : t("demo.noInternet")}
                </p>
                <Button
                  type="button"
                  disabled={busy}
                  onClick={() => load.mutate(demo.id)}
                  className="mt-auto"
                >
                  {isThis && <Loader2 className="size-4 animate-spin" aria-hidden />}
                  {isThis ? t("demo.loadingDemo", { name: demo.name }) : t("demo.load", { name: demo.name })}
                </Button>
              </li>
            );
          })}
        </ul>
      )}

      {busy && (
        <p role="status" className="text-sm text-muted-foreground">
          {t("demo.progress")}
        </p>
      )}
      {load.isError && (
        <Alert variant="errorBox" as="div" className="text-left">
          {t("demo.loadError")}{" "}
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => pending && load.mutate(pending)}
          >
            {t("demo.retry")}
          </Button>
        </Alert>
      )}

      <p className="text-sm text-muted-foreground">
        {t("demo.own")}{" "}
        <Link to="/fuentes-de-datos" className="font-medium text-primary underline underline-offset-4">
          {t("demo.connect")}
        </Link>
      </p>
    </section>
  );
}
