import { useState, type FormEvent } from "react";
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
import type { ManagedUser, UserInput } from "./api";

/** Crea un usuario o, con `user`, cambia su correo, su contraseña y si administra. */
export function UserDialog({
  user,
  pending,
  error,
  onSubmit,
  onClose,
}: {
  user: ManagedUser | null;
  pending: boolean;
  error: string | null;
  onSubmit: (input: UserInput) => void;
  onClose: () => void;
}) {
  const [email, setEmail] = useState(user?.email ?? "");
  const [password, setPassword] = useState("");
  const [isAdmin, setIsAdmin] = useState(user?.is_admin ?? false);

  function submit(event: FormEvent) {
    event.preventDefault();
    onSubmit({ email: email.trim(), password, is_admin: isAdmin });
  }

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{user ? "Editar usuario" : "Nuevo usuario"}</DialogTitle>
          <DialogDescription>
            {user
              ? "Si pones una contraseña nueva, dásela tú: se cerrarán sus sesiones abiertas."
              : "Después de crearlo, asígnale un rol en cada fuente de datos."}
          </DialogDescription>
        </DialogHeader>
        <form onSubmit={submit} className="grid gap-3">
          <label className="grid gap-1 text-sm font-medium">
            Correo
            <Input type="email" value={email} onChange={(e) => setEmail(e.target.value)} required />
          </label>
          <label className="grid gap-1 text-sm font-medium">
            {user ? "Contraseña nueva (vacía: no cambia)" : "Contraseña"}
            <Input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required={user === null}
              minLength={8}
              autoComplete="new-password"
            />
          </label>
          <label className="flex items-center gap-2 text-sm">
            <input type="checkbox" checked={isAdmin} onChange={(e) => setIsAdmin(e.target.checked)} />
            Es administrador
          </label>
          {error && (
            <Alert variant="error" className="text-sm">
              {error}
            </Alert>
          )}
          <DialogFooter>
            <Button type="button" variant="outline" onClick={onClose}>
              Cancelar
            </Button>
            <Button type="submit" disabled={pending}>
              {user ? "Guardar" : "Crear usuario"}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
