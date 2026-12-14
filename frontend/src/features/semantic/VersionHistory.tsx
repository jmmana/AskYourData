import { useQuery } from "@tanstack/react-query";
import { useAuth } from "@/features/auth/AuthProvider";
import { listVersions } from "./api";
import { Table, TableBody, TableCaption, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Alert } from "@/components/ui/alert";
import { useI18n } from "@/lib/i18n";

const dateFormat = new Intl.DateTimeFormat("es", {
  dateStyle: "medium",
  timeStyle: "short",
});

export function VersionHistory({ datasourceId }: { datasourceId: string }) {
  const { user } = useAuth();
  const { t } = useI18n();
  const versions = useQuery({
    queryKey: ["semantic-versions", datasourceId],
    queryFn: () => listVersions(datasourceId),
  });

  if (versions.isPending) return <p className="text-sm text-muted-foreground">Cargando…</p>;
  if (versions.isError) {
    return (
      <Alert variant="error" className="text-sm">
        No se pudo cargar el historial.
      </Alert>
    );
  }
  if (versions.data.length === 0) {
    return <p className="text-sm text-muted-foreground">Todavía no hay versiones publicadas.</p>;
  }

  // La API solo devuelve el id del autor: el propio usuario se reconoce por su correo.
  function author(id: string | null): string {
    if (id === null) return "Sistema";
    return id === user?.id ? user.email : `Usuario ${id.slice(0, 8)}`;
  }

  return (
    <Table className="w-full text-sm">
      <TableCaption className="sr-only">Historial de versiones</TableCaption>
      <TableHeader>
        <TableRow className="border-b text-left text-muted-foreground">
          <TableHead scope="col" className="py-2 pr-4 font-medium">
            Versión
          </TableHead>
          <TableHead scope="col" className="py-2 pr-4 font-medium">
            Fecha
          </TableHead>
          <TableHead scope="col" className="py-2 font-medium">
            Autor
          </TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {versions.data.map((item) => (
          <TableRow key={item.version} className="border-b">
            <TableCell className="py-2 pr-4 font-medium">v{item.version}</TableCell>
            <TableCell className="py-2 pr-4">{dateFormat.format(new Date(item.created_at))}</TableCell>
            <TableCell className="py-2">
              {item.auto_generated ? t("semantic.versions.auto") : author(item.created_by)}
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}
