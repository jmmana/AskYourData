import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useId, useState } from "react";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { SelectField, type SelectOption } from "@/components/ui/select-field";
import { useI18n } from "@/lib/i18n";
import type { Dashboard } from "./api";
import {
  getReport,
  saveReport,
  sendReportNow,
  stopReport,
  type Frequency,
  type ReportStatus,
} from "./reportApi";

const LAST_DAY = 31;
const HOURS = Array.from({ length: 24 }, (_, hour) => ({
  value: String(hour),
  label: `${String(hour).padStart(2, "0")}:00`,
}));

function Field({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: string | number;
  options: SelectOption[];
  onChange: (value: string) => void;
}) {
  const id = useId();
  return (
    <div className="flex min-w-0 flex-1 flex-col gap-1.5">
      <label htmlFor={id} className="text-sm font-medium">
        {label}
      </label>
      <SelectField
        id={id}
        className="h-9 rounded-md border border-input bg-card px-3 text-sm"
        value={value}
        onChange={(event) => onChange(event.target.value)}
        options={options}
      />
    </div>
  );
}

function ReportForm({
  dashboardId,
  status,
  onClose,
}: {
  dashboardId: string;
  status: ReportStatus;
  onClose: () => void;
}) {
  const { t, locale } = useI18n();
  const client = useQueryClient();
  const { schedule } = status;
  const [frequency, setFrequency] = useState<Frequency>(schedule?.frequency ?? "weekly");
  const [day, setDay] = useState(schedule?.day ?? 0);
  const [hour, setHour] = useState(schedule?.hour ?? 8);
  // La primera vez, la de este navegador: es la hora que la persona ve en su reloj. Después no
  // cambia sola por abrirlo desde un viaje.
  const timezone = schedule?.timezone ?? Intl.DateTimeFormat().resolvedOptions().timeZone;

  const refresh = () => client.invalidateQueries({ queryKey: ["report", dashboardId] });
  const save = useMutation({
    mutationFn: () => saveReport(dashboardId, { frequency, day, hour, timezone }),
    onSuccess: (saved) => client.setQueryData(["report", dashboardId], saved),
  });
  const sendNow = useMutation({ mutationFn: () => sendReportNow(dashboardId) });
  const stop = useMutation({
    mutationFn: () => stopReport(dashboardId),
    onSuccess: async () => {
      await refresh();
      onClose();
    },
  });

  // 1 de enero de 2024 fue lunes.
  const weekdays = Array.from({ length: 7 }, (_, index) => ({
    value: String(index),
    label: new Date(2024, 0, index + 1).toLocaleDateString(locale, { weekday: "long" }),
  }));
  const monthDays = Array.from({ length: LAST_DAY }, (_, index) => ({
    value: String(index + 1),
    label: index + 1 === LAST_DAY ? t("report.lastDay") : String(index + 1),
  }));
  const when = (iso: string) =>
    new Date(iso).toLocaleString(locale, { dateStyle: "medium", timeStyle: "short" });
  const error = save.error ?? sendNow.error ?? stop.error;

  return (
    <form
      className="flex min-w-0 flex-col gap-4"
      onSubmit={(event) => {
        event.preventDefault();
        sendNow.reset();
        save.mutate();
      }}
    >
      <div className="flex flex-wrap gap-3">
        <Field
          label={t("report.frequency")}
          value={frequency}
          options={(["daily", "weekly", "monthly"] as const).map((value) => ({
            value,
            label: t(`report.${value}`),
          }))}
          onChange={(value) => {
            setFrequency(value as Frequency);
            setDay(value === "monthly" ? 1 : 0);
          }}
        />
        {frequency !== "daily" && (
          <Field
            label={t(frequency === "weekly" ? "report.weekday" : "report.monthDay")}
            value={day}
            options={frequency === "weekly" ? weekdays : monthDays}
            onChange={(value) => setDay(Number(value))}
          />
        )}
        <Field
          label={t("report.hour")}
          value={hour}
          options={HOURS}
          onChange={(value) => setHour(Number(value))}
        />
      </div>
      <div role="status" className="text-sm text-muted-foreground">
        <p>{t("report.zone", { zone: timezone.replaceAll("_", " ") })}</p>
        {schedule && <p>{t("report.next", { date: when(schedule.next_run_at) })}</p>}
        {schedule?.last_sent_at && <p>{t("report.last", { date: when(schedule.last_sent_at) })}</p>}
        {sendNow.isSuccess && <p className="text-foreground">{t("report.sending")}</p>}
      </div>
      {schedule?.last_error && !sendNow.isSuccess && (
        <Alert variant="warning" className="text-sm">
          {t("report.failed", { reason: schedule.last_error })}
        </Alert>
      )}
      {error && (
        <Alert variant="error" className="text-sm">
          {error.message}
        </Alert>
      )}
      <DialogFooter>
        {schedule && (
          <>
            <Button
              type="button"
              variant="outline"
              className="sm:mr-auto"
              disabled={stop.isPending}
              onClick={() => stop.mutate()}
            >
              {t("report.stop")}
            </Button>
            <Button
              type="button"
              variant="outline"
              disabled={sendNow.isPending || sendNow.isSuccess}
              onClick={() => sendNow.mutate()}
            >
              {t("report.sendNow")}
            </Button>
          </>
        )}
        <Button type="submit" disabled={save.isPending}>
          {t("chat.save")}
        </Button>
      </DialogFooter>
    </form>
  );
}

/** Cada cuánto recibe este tablero en su correo quien lo está viendo. */
export function ReportDialog({
  dashboard,
  onClose,
}: {
  dashboard: Dashboard;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const report = useQuery({
    queryKey: ["report", dashboard.id],
    queryFn: () => getReport(dashboard.id),
    refetchOnWindowFocus: false,
  });
  const status = report.data;
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent closeLabel={t("dashboards.close")}>
        <DialogHeader>
          <DialogTitle>{t("report.title")}</DialogTitle>
          <DialogDescription>
            {status &&
              t(status.enabled ? "report.desc" : "report.disabled", { email: status.email })}
          </DialogDescription>
        </DialogHeader>
        {report.error && <Alert variant="error">{report.error.message}</Alert>}
        {status?.enabled && (
          <ReportForm dashboardId={dashboard.id} status={status} onClose={onClose} />
        )}
      </DialogContent>
    </Dialog>
  );
}
