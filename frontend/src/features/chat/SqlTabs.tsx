import { Database, Workflow } from "lucide-react";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useI18n } from "@/lib/i18n";
import type { DiagramTabsProps, SqlTab } from "./SqlDialog";
import { SqlDiagramView } from "./SqlDiagramView";

/**
 * Pestañas «Diagrama» y «SQL» del modal. Se cargan solo cuando hay diagrama, así ni las pestañas
 * ni el diagrama pesan en el chat embebido.
 */
export function SqlTabs({ diagram, code, tab, onTabChange }: DiagramTabsProps) {
  const { t } = useI18n();
  return (
    <Tabs value={tab} onValueChange={(value) => onTabChange(value as SqlTab)} className="min-w-0">
      <TabsList>
        <TabsTrigger value="diagram" className="gap-1.5">
          <Workflow className="size-4" aria-hidden />
          {t("chat.sqlDiagram.tab")}
        </TabsTrigger>
        <TabsTrigger value="sql" className="gap-1.5">
          <Database className="size-4" aria-hidden />
          SQL
        </TabsTrigger>
      </TabsList>
      <TabsContent value="diagram">
        <SqlDiagramView diagram={diagram} />
      </TabsContent>
      <TabsContent value="sql">{code}</TabsContent>
    </Tabs>
  );
}
