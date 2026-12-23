import { useMutation } from "@tanstack/react-query";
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
import { removeTwoFactor, type ManagedUser } from "./api";

interface RemoveTwoFactorDialogProps {
  user: ManagedUser;
  onDone: () => void;
  onClose: () => void;
}

/** Para quien perdió el teléfono y los códigos de recuperación. */
export function RemoveTwoFactorDialog({ user, onDone, onClose }: RemoveTwoFactorDialogProps) {
  const remove = useMutation({
    mutationFn: () => removeTwoFactor(user.id),
    onSuccess: () => {
      onDone();
      onClose();
    },
  });
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Quitar los dos pasos</DialogTitle>
          <DialogDescription>
            {user.email} volverá a entrar solo con su contraseña. Antes de hacerlo, confirma por otro
            medio que es esa persona quien lo pide.
          </DialogDescription>
        </DialogHeader>
        {remove.error && (
          <Alert variant="error" className="text-sm">
            {remove.error.message}
          </Alert>
        )}
        <DialogFooter>
          <Button variant="outline" onClick={onClose}>
            Cancelar
          </Button>
          <Button variant="destructive" disabled={remove.isPending} onClick={() => remove.mutate()}>
            Quitar
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
