import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { QRCodeSVG } from "qrcode.react";
import { useId, useState, type FormEvent, type ReactNode } from "react";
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
import { Input } from "@/components/ui/input";
import { useI18n } from "@/lib/i18n";
import {
  disableTwoFactor,
  enableTwoFactor,
  getTwoFactor,
  startTwoFactor,
  type Enrollment,
} from "./twoFactorApi";

const STATUS_KEY = ["two-factor"];

interface FieldProps {
  label: string;
  type?: "password" | "text";
  autoComplete: string;
  value: string;
  onChange: (value: string) => void;
}

function Field({ label, type = "text", autoComplete, value, onChange }: FieldProps) {
  const id = useId();
  return (
    <div className="flex flex-col gap-1.5">
      <label htmlFor={id} className="text-sm font-medium">
        {label}
      </label>
      <Input
        id={id}
        type={type}
        autoComplete={autoComplete}
        required
        value={value}
        onChange={(event) => onChange(event.target.value)}
      />
    </div>
  );
}

interface StepProps {
  submit: string;
  pending: boolean;
  error: Error | null;
  destructive?: boolean;
  onSubmit: () => void;
  onClose: () => void;
  children: ReactNode;
}

/** Un paso del diálogo: sus campos, el error del servidor y los botones. */
function Step({ submit, pending, error, destructive, onSubmit, onClose, children }: StepProps) {
  const { t } = useI18n();
  return (
    <form
      className="flex flex-col gap-4"
      onSubmit={(event: FormEvent) => {
        event.preventDefault();
        onSubmit();
      }}
    >
      {children}
      {error && (
        <Alert variant="error" className="text-sm">
          {error.message || t("twoFactor.failed")}
        </Alert>
      )}
      <DialogFooter>
        <Button type="button" variant="outline" onClick={onClose}>
          {t("chat.cancel")}
        </Button>
        <Button type="submit" variant={destructive ? "destructive" : "default"} disabled={pending}>
          {submit}
        </Button>
      </DialogFooter>
    </form>
  );
}

function StartStep({
  onStarted,
  onClose,
}: {
  onStarted: (enrollment: Enrollment) => void;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const [password, setPassword] = useState("");
  const start = useMutation({ mutationFn: () => startTwoFactor(password), onSuccess: onStarted });
  return (
    <Step
      submit={t("twoFactor.start")}
      pending={start.isPending}
      error={start.error}
      onSubmit={() => start.mutate()}
      onClose={onClose}
    >
      <p className="text-sm">{t("twoFactor.off")}</p>
      <p className="text-sm text-muted-foreground">{t("twoFactor.sso")}</p>
      <Field
        label={t("twoFactor.password")}
        type="password"
        autoComplete="current-password"
        value={password}
        onChange={setPassword}
      />
    </Step>
  );
}

function ScanStep({
  enrollment,
  onEnabled,
  onClose,
}: {
  enrollment: Enrollment;
  onEnabled: (codes: string[]) => void;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const [code, setCode] = useState("");
  const enable = useMutation({ mutationFn: () => enableTwoFactor(code), onSuccess: onEnabled });
  return (
    <Step
      submit={t("twoFactor.confirm")}
      pending={enable.isPending}
      error={enable.error}
      onSubmit={() => enable.mutate()}
      onClose={onClose}
    >
      <p className="text-sm">{t("twoFactor.scan")}</p>
      {/* Siempre negro sobre blanco: en modo oscuro muchas cámaras no lo leen invertido. */}
      <div className="self-center rounded-lg bg-white p-3">
        <QRCodeSVG value={enrollment.uri} size={176} title={t("twoFactor.qr")} />
      </div>
      <p className="text-xs text-muted-foreground">
        {t("twoFactor.manual")}{" "}
        <code className="break-all font-mono text-foreground">{enrollment.secret}</code>
      </p>
      <Field
        label={t("auth.code")}
        autoComplete="one-time-code"
        value={code}
        onChange={setCode}
      />
    </Step>
  );
}

function RecoveryStep({ codes, onClose }: { codes: string[]; onClose: () => void }) {
  const { t } = useI18n();
  const [copied, setCopied] = useState(false);
  return (
    <div className="flex flex-col gap-4">
      <Alert variant="warning" className="text-sm">
        {t("twoFactor.recovery")}
      </Alert>
      <ul className="grid grid-cols-2 gap-2 rounded-lg border bg-muted/40 p-3 font-mono text-sm">
        {codes.map((code) => (
          <li key={code}>{code}</li>
        ))}
      </ul>
      <DialogFooter>
        <Button
          type="button"
          variant="outline"
          onClick={() =>
            void navigator.clipboard?.writeText(codes.join("\n")).then(() => setCopied(true))
          }
        >
          {t(copied ? "twoFactor.copied" : "twoFactor.copy")}
        </Button>
        <Button type="button" onClick={onClose}>
          {t("twoFactor.finish")}
        </Button>
      </DialogFooter>
    </div>
  );
}

function DisableStep({ left, onClose }: { left: number; onClose: () => void }) {
  const { t } = useI18n();
  const client = useQueryClient();
  const [password, setPassword] = useState("");
  const [code, setCode] = useState("");
  const disable = useMutation({
    mutationFn: () => disableTwoFactor(password, code),
    onSuccess: () => client.invalidateQueries({ queryKey: STATUS_KEY }),
  });
  return (
    <Step
      submit={t("twoFactor.disable")}
      pending={disable.isPending}
      error={disable.error}
      destructive
      onSubmit={() => disable.mutate()}
      onClose={onClose}
    >
      <p className="text-sm">{t("twoFactor.on", { count: left })}</p>
      <Field
        label={t("twoFactor.password")}
        type="password"
        autoComplete="current-password"
        value={password}
        onChange={setPassword}
      />
      <Field label={t("auth.code")} autoComplete="one-time-code" value={code} onChange={setCode} />
    </Step>
  );
}

/** Activa o quita la verificación en dos pasos de la cuenta propia. */
export default function TwoFactorDialog({ onClose }: { onClose: () => void }) {
  const { t } = useI18n();
  const status = useQuery({ queryKey: STATUS_KEY, queryFn: getTwoFactor, gcTime: 0 });
  const [enrollment, setEnrollment] = useState<Enrollment | null>(null);
  const [codes, setCodes] = useState<string[] | null>(null);

  let step: ReactNode = null;
  if (codes) step = <RecoveryStep codes={codes} onClose={onClose} />;
  else if (enrollment)
    step = <ScanStep enrollment={enrollment} onEnabled={setCodes} onClose={onClose} />;
  else if (status.data?.enabled)
    step = <DisableStep left={status.data.recovery_codes_left} onClose={onClose} />;
  else if (status.data) step = <StartStep onStarted={setEnrollment} onClose={onClose} />;

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="sm:max-w-md" closeLabel={t("password.close")}>
        <DialogHeader>
          <DialogTitle>{t("twoFactor.title")}</DialogTitle>
          <DialogDescription>{t("twoFactor.desc")}</DialogDescription>
        </DialogHeader>
        {status.isError && (
          <Alert variant="error" className="text-sm">
            {status.error.message || t("twoFactor.failed")}
          </Alert>
        )}
        {step}
      </DialogContent>
    </Dialog>
  );
}
