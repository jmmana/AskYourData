import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Plus, Users } from "lucide-react";
import { useState, type FormEvent } from "react";
import { Badge } from "@/components/ui/badge";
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
import { createUser, deleteUser, listUsers, putGrants, updateUser, type ManagedUser, type UserInput } from "./api";
import { Alert } from "@/components/ui/alert";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useI18n } from "@/lib/i18n";
import { GrantsDialog } from "./GrantsDialog";

const errorText = (error: unknown) => (error instanceof Error ? error.message : null);

/** Crea un usuario o, con `user`, cambia su correo, su contraseña y si administra. */
function UserDialog({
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

export function UsersPage() {
  const { t } = useI18n();
  const queryClient = useQueryClient();
  const users = useQuery({ queryKey: ["users"], queryFn: listUsers });
  const [creating, setCreating] = useState(false);
  const [editing, setEditing] = useState<ManagedUser | null>(null);
  const [changing, setChanging] = useState<ManagedUser | null>(null);
  const [removing, setRemoving] = useState<ManagedUser | null>(null);
  const refresh = () => queryClient.invalidateQueries({ queryKey: ["users"] });

  const create = useMutation({
    mutationFn: createUser,
    onSuccess: () => {
      setCreating(false);
      void refresh();
    },
  });
  const change = useMutation({
    mutationFn: ({ id, input: { password, ...rest } }: { id: string; input: UserInput }) =>
      updateUser(id, password ? { ...rest, password } : rest),
    onSuccess: () => {
      setChanging(null);
      void refresh();
    },
  });
  const grants = useMutation({
    mutationFn: ({ id, items }: { id: string; items: Parameters<typeof putGrants>[1] }) =>
      putGrants(id, items),
    onSuccess: () => {
      setEditing(null);
      void refresh();
    },
  });
  const remove = useMutation({
    mutationFn: (id: string) => deleteUser(id),
    onSuccess: () => {
      setRemoving(null);
      void refresh();
    },
  });

  return (
    <section className="mx-auto grid max-w-6xl gap-6">
      <div className="flex items-start justify-between gap-4">
        <div className="grid gap-1">
          <h1 className="flex items-center gap-2 text-2xl font-semibold tracking-tight">
            <Users className="size-6" aria-hidden /> {t("users.title")}
          </h1>
          <p className="text-muted-foreground">{t("users.subtitle")}</p>
        </div>
        <Button
          onClick={() => {
            create.reset();
            setCreating(true);
          }}
        >
          <Plus aria-hidden /> {t("users.new")}
        </Button>
      </div>

      {users.isError && (
        <Alert variant="error" className="text-sm">
          {errorText(users.error) ?? t("users.loadError")}
        </Alert>
      )}
      {users.data && users.data.length > 0 && (
        <div className="overflow-x-auto rounded-lg border bg-card">
          <Table className="w-full text-left text-sm">
            <TableHeader className="border-b text-xs text-muted-foreground">
              <TableRow>
                {["Correo", "Permisos", "Acciones"].map((h) => (
                  <TableHead key={h} className="px-3 py-2 font-medium">
                    {h}
                  </TableHead>
                ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              {users.data.map((user) => (
                <TableRow key={user.id} className="border-b align-top last:border-0">
                  <TableCell className="px-3 py-2 font-medium">
                    {user.email} {user.is_admin && <Badge>{t("users.admin")}</Badge>}
                  </TableCell>
                  <TableCell className="px-3 py-2">
                    {user.grants.length === 0
                      ? t("users.noGrants")
                      : t("users.grantsCount", { count: user.grants.length })}
                  </TableCell>
                  <TableCell className="px-3 py-2">
                    <div className="flex gap-1">
                      <Button
                        variant="ghost"
                        size="sm"
                        aria-label={`Editar ${user.email}`}
                        onClick={() => {
                          change.reset();
                          setChanging(user);
                        }}
                      >
                        {t("users.edit")}
                      </Button>
                      <Button
                        variant="ghost"
                        size="sm"
                        aria-label={`Permisos de ${user.email}`}
                        onClick={() => {
                          grants.reset();
                          setEditing(user);
                        }}
                      >
                        {t("users.permissions")}
                      </Button>
                      <Button
                        variant="ghost"
                        size="sm"
                        aria-label={`Eliminar ${user.email}`}
                        onClick={() => {
                          remove.reset();
                          setRemoving(user);
                        }}
                      >
                        {t("users.delete")}
                      </Button>
                    </div>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      )}

      {creating && (
        <UserDialog
          user={null}
          pending={create.isPending}
          error={errorText(create.error)}
          onSubmit={(input) => create.mutate(input)}
          onClose={() => setCreating(false)}
        />
      )}
      {changing && (
        <UserDialog
          key={changing.id}
          user={changing}
          pending={change.isPending}
          error={errorText(change.error)}
          onSubmit={(input) => change.mutate({ id: changing.id, input })}
          onClose={() => setChanging(null)}
        />
      )}
      {editing && (
        <GrantsDialog
          key={editing.id}
          user={editing}
          pending={grants.isPending}
          error={errorText(grants.error)}
          onSubmit={(items) => grants.mutate({ id: editing.id, items })}
          onClose={() => setEditing(null)}
        />
      )}
      {removing && (
        <Dialog open onOpenChange={(open) => !open && setRemoving(null)}>
          <DialogContent>
            <DialogHeader>
              <DialogTitle>Eliminar usuario</DialogTitle>
              <DialogDescription>
                ¿Eliminar a {removing.email}? Perderá el acceso y todos sus permisos.
              </DialogDescription>
            </DialogHeader>
            {remove.error && (
              <Alert variant="error" className="text-sm">
                {errorText(remove.error)}
              </Alert>
            )}
            <DialogFooter>
              <Button variant="outline" onClick={() => setRemoving(null)}>
                Cancelar
              </Button>
              <Button
                variant="destructive"
                disabled={remove.isPending}
                onClick={() => remove.mutate(removing.id)}
              >
                Confirmar eliminación
              </Button>
            </DialogFooter>
          </DialogContent>
        </Dialog>
      )}
    </section>
  );
}
