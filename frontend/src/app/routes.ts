import {
  Bot,
  Database,
  FlaskConical,
  LayoutDashboard,
  MessageSquare,
  Plug,
  ScrollText,
  Table2,
  Users,
  type LucideIcon,
} from "lucide-react";

import type { TranslationKey } from "@/lib/i18n";

export interface AppRoute {
  path: string;
  title: string;
  description: string;
  titleKey: TranslationKey;
  descriptionKey: TranslationKey;
  icon: LucideIcon;
  /** Solo la ven los administradores; el servidor sigue imponiendo el permiso. */
  adminOnly?: boolean;
}

export const appRoutes: AppRoute[] = [
  {
    path: "/chat",
    title: "Chat",
    description: "Aquí podrás hacer preguntas sobre tus datos en lenguaje natural.",
    titleKey: "route./chat.title",
    descriptionKey: "route./chat.desc",
    icon: MessageSquare,
  },
  {
    path: "/tableros",
    title: "Tableros",
    description: "Aquí podrás ver juntas tus preguntas guardadas, con los datos de hoy.",
    titleKey: "route./tableros.title",
    descriptionKey: "route./tableros.desc",
    icon: LayoutDashboard,
  },
  {
    path: "/modelo-semantico",
    title: "Modelo semántico",
    description: "Aquí podrás describir tablas, métricas y reglas de seguridad.",
    titleKey: "route./modelo-semantico.title",
    descriptionKey: "route./modelo-semantico.desc",
    icon: Table2,
    adminOnly: true,
  },
  {
    path: "/proveedores-ia",
    title: "Proveedores de IA",
    description: "Aquí podrás configurar y probar los proveedores de IA.",
    titleKey: "route./proveedores-ia.title",
    descriptionKey: "route./proveedores-ia.desc",
    icon: Bot,
    adminOnly: true,
  },
  {
    path: "/fuentes-de-datos",
    title: "Fuentes de datos",
    description: "Aquí podrás conectar y revisar las bases de datos.",
    titleKey: "route./fuentes-de-datos.title",
    descriptionKey: "route./fuentes-de-datos.desc",
    icon: Database,
    adminOnly: true,
  },
  {
    path: "/integraciones",
    title: "Integraciones",
    description: "Aquí podrás administrar las API keys de las apps que integran AskYourData.",
    titleKey: "route./integraciones.title",
    descriptionKey: "route./integraciones.desc",
    icon: Plug,
    adminOnly: true,
  },
  {
    path: "/usuarios",
    title: "Usuarios",
    description: "Aquí podrás administrar usuarios, su rol por fuente y sus atributos.",
    titleKey: "route./usuarios.title",
    descriptionKey: "route./usuarios.desc",
    icon: Users,
    adminOnly: true,
  },
  {
    path: "/auditoria",
    title: "Auditoría",
    description: "Aquí podrás revisar quién preguntó qué y qué SQL se ejecutó.",
    titleKey: "route./auditoria.title",
    descriptionKey: "route./auditoria.desc",
    icon: ScrollText,
    adminOnly: true,
  },
  {
    path: "/evaluacion",
    title: "Evaluación",
    description: "Aquí podrás comparar modelos con el set de preguntas de referencia.",
    titleKey: "route./evaluacion.title",
    descriptionKey: "route./evaluacion.desc",
    icon: FlaskConical,
    adminOnly: true,
  },
];
