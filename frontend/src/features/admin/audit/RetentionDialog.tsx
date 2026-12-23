import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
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
import { SelectField } from "@/components/ui/select-field";
import {
  getRetention,
  previewRetention,
  saveRetention,
  type Expired,
  type Retention,
  type RetentionInfo,
} from "./retentionApi";

const MAX_DAYS = 3650;
const FOREVER = "";
const CUSTOM = "otro";
const PRESETS: [number, string][] = [
  [7, "1 semana"],
  [31, "1 mes"],
  [90, "3 meses"],
  [180, "6 meses"],
  [365, "1 año"],
  [730, "2 años"],
];
const selectClass = "h-9 w-full rounded-md border border-input bg-card px-3 py-1 text-sm";

const count = (n: number, one: string, many: string) =>
  `${n.toLocaleString("es")} ${n === 1 ? one : many}`;

/** Qué se borraría, en una frase; `null` si nada cumple todavía el plazo. */
function warning({ turns, prompts }: Expired): string | null {
  const parts = [
    turns > 0 && count(turns, "turno de la auditoría", "turnos de la auditoría"),
    prompts > 0 && `el texto enviado a la IA de ${count(prompts, "turno", "turnos")}`,
  ].filter(Boolean);
  return parts.length ? `Al guardar se borrará ahora ${parts.join(" y ")}. No se puede deshacer.` : null;
}

interface TermProps {
  label: string;
  help: string;
  min: number;
  value: number | null;
  onChange: (days: number | null) => void;
}

function Term({ label, help, min, value, onChange }: TermProps) {
  const presets = PRESETS.filter(([days]) => days >= min);
  const [custom, setCustom] = useState(
    value !== null && !presets.some(([days]) => days === value),
  );
  return (
    <div className="grid gap-1">
      <label className="grid gap-1 text-sm font-medium">
        {label}
        <SelectField
          className={selectClass}
          value={custom ? CUSTOM : (value ?? FOREVER)}
          onChange={(event) => {
            const chosen = event.target.value;
            setCustom(chosen === CUSTOM);
            if (chosen !== CUSTOM) onChange(chosen === FOREVER ? null : Number(chosen));
            else onChange(value ?? 365);
          }}
        >
          <option value={FOREVER}>Siempre</option>
          {presets.map(([days, name]) => (
            <option key={days} value={days}>
              {name}
            </option>
          ))}
          <option value={CUSTOM}>Otro plazo…</option>
        </SelectField>
      </label>
      {custom && (
        <label className="flex items-center gap-2 text-sm">
          <Input
            type="number"
            className="w-28"
            aria-label={`${label}: días`}
            min={min}
            max={MAX_DAYS}
            value={value || ""}
            onChange={(event) => onChange(Number(event.target.value))}
          />
          días (de {min} a {MAX_DAYS})
        </label>
      )}
      <p className="text-xs text-muted-foreground">{help}</p>
    </div>
  );
}

const valid = (days: number | null, min: number) =>
  days === null || (Number.isInteger(days) && days >= min && days <= MAX_DAYS);

function RetentionForm({ current, onClose }: { current: RetentionInfo; onClose: () => void }) {
  const client = useQueryClient();
  const [terms, setTerms] = useState<Retention>({
    audit_days: current.audit_days,
    prompts_days: current.prompts_days,
  });
  const ready = valid(terms.audit_days, 31) && valid(terms.prompts_days, 1);
  const preview = useQuery({
    queryKey: ["audit-retention-preview", terms],
    queryFn: () => previewRetention(terms),
    enabled: ready,
    gcTime: 0,
  });
  const save = useMutation({
    mutationFn: () => saveRetention(terms),
    onSuccess: async () => {
      await client.invalidateQueries({
        predicate: ({ queryKey }) => String(queryKey[0]).startsWith("audit"),
      });
      onClose();
    },
  });
  const lost = ready && preview.data ? warning(preview.data) : null;
  const error = save.error ?? preview.error;
  return (
    <form
      className="grid gap-4"
      onSubmit={(event) => {
        event.preventDefault();
        save.mutate();
      }}
    >
      <p className="text-sm text-muted-foreground">
        Hoy hay {count(current.total, "turno guardado", "turnos guardados")}
        {current.oldest && `, el más antiguo del ${new Date(current.oldest).toLocaleDateString("es")}`}.
      </p>
      <Term
        label="Guardar los turnos"
        help="Quién preguntó, qué SQL se ejecutó y cuánto costó. Mínimo 31 días: los presupuestos mensuales usan ese costo."
        min={31}
        value={terms.audit_days}
        onChange={(audit_days) => setTerms((now) => ({ ...now, audit_days }))}
      />
      <Term
        label="Guardar el texto enviado a la IA"
        help="Es lo que más espacio ocupa. Al cumplirse el plazo se quita solo ese texto y el turno sigue en la auditoría."
        min={1}
        value={terms.prompts_days}
        onChange={(prompts_days) => setTerms((now) => ({ ...now, prompts_days }))}
      />
      {lost && (
        <Alert variant="warning" className="text-sm">
          {lost}
        </Alert>
      )}
      {error && (
        <Alert variant="error" className="text-sm">
          {error.message}
        </Alert>
      )}
      <DialogFooter>
        <Button type="button" variant="outline" onClick={onClose}>
          Cancelar
        </Button>
        <Button
          type="submit"
          variant={lost ? "destructive" : "default"}
          disabled={!ready || !preview.isSuccess || save.isPending}
        >
          {lost ? "Guardar y borrar" : "Guardar"}
        </Button>
      </DialogFooter>
    </form>
  );
}

/** Cuánto tiempo se guarda la auditoría. Mientras nadie elija un plazo, no se borra nada. */
export function RetentionDialog({ onClose }: { onClose: () => void }) {
  const current = useQuery({ queryKey: ["audit-retention"], queryFn: getRetention, gcTime: 0 });
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-w-xl">
        <DialogHeader>
          <DialogTitle>Cuánto tiempo guardar la auditoría</DialogTitle>
          <DialogDescription>
            Lo que cumpla el plazo se borra una vez al día. Las conversaciones no se borran.
          </DialogDescription>
        </DialogHeader>
        {current.isError && (
          <Alert variant="error" className="text-sm">
            {current.error.message}
          </Alert>
        )}
        {current.data && <RetentionForm current={current.data} onClose={onClose} />}
      </DialogContent>
    </Dialog>
  );
}
