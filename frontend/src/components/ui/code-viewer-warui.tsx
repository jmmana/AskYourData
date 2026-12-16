import { WarCodeView } from "@warlockcode/warui-react";
import type { WarCodeBody } from "@/components/ui/code-viewer";

/**
 * Cuerpo del visor de código con WarUI (WarCodeView). Solo lo carga la aplicación completa: el
 * embed lo reemplaza por `embed/src/no-warui-code-viewer.ts` (ver `embed/vite.shared.ts`) y no
 * incluye ningún código de WarUI. El botón Copiar y el formato SQL siguen siendo de `CodeViewer`.
 */
const WarCodeViewBody: WarCodeBody = ({ code, language = "sql", dialect = "sql" }) => (
  <WarCodeView
    code={code}
    language={language}
    dialect={dialect}
    noHeader
    locale="es"
    maxHeight="60vh"
  />
);

export const warCodeBody: WarCodeBody | null = WarCodeViewBody;
