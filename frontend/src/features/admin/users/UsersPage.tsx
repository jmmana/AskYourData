import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Plus, Users } from "lucide-react";
import { useState } from "react";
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
import {
  createUser,
  deleteUser,
  listTwoFactor,
  listUsers,
  putGrants,
  updateUser,
  type ManagedUser,
  type UserInput,
} from "./api";
import { Alert } from "@/components/ui/alert";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useAuth } from "@/features/auth/AuthProvider";
import { useI18n } from "@/lib/i18n";
import { GrantsDialog } from "./GrantsDialog";
import { RemoveTwoFactorDialog } from "./RemoveTwoFactorDialog";
import { UserDialog } from "./UserDialog";

const errorText = (error: unknown) => (error instanceof Error ? error.message : null);

export function UsersPage() {
  const { t } = useI18n();
  const { user: me } = useAuth();
  const queryClient = useQueryClient();
  const users = useQuery({ queryKey: ["users"], queryFn: listUsers });
  const twoFactor = useQuery({ queryKey: ["users", "two-factor"], queryFn: listTwoFactor });
  const [creating, setCreating] = useState(false);
  const [editing, setEditing] = useState<ManagedUser | null>(null);
  const [changing, setChanging] = useState<ManagedUser | null>(null);
  const [removing, setRemoving] = useState<ManagedUser | null>(null);
  const [unlocking, setUnlocking] = useState<ManagedUser | null>(null);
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
                    {user.email} {user.is_admin && <Badge>{t("users.admin")}</Badge>}{" "}
                    {twoFactor.data?.includes(user.id) && <Badge variant="outline">Dos pasos</Badge>}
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
                      {twoFactor.data?.includes(user.id) && user.id !== me?.id && (
                        <Button
                          variant="ghost"
                          size="sm"
                          aria-label={`Quitar los dos pasos de ${user.email}`}
                          onClick={() => setUnlocking(user)}
                        >
                          Quitar dos pasos
                        </Button>
                      )}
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
      {unlocking && (
        <RemoveTwoFactorDialog
          user={unlocking}
          onDone={() => void refresh()}
          onClose={() => setUnlocking(null)}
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
