import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";

export type Locale = "es" | "en";

const STORAGE_KEY = "askyourdata.lang";

const es = {
  // Navegación y layout
  "nav.principal": "Principal",
  "nav.openMenu": "Abrir menú",
  "nav.menuTitle": "Menú",
  "nav.menuDesc": "Navegación principal",
  "nav.collapseMenu": "Contraer menú",
  "nav.expandMenu": "Expandir menú",
  "nav.logout": "Cerrar sesión",
  "nav.preferences": "Preferencias",
  "nav.theme": "Tema",
  "nav.theme.system": "Sistema",
  "nav.theme.light": "Claro",
  "nav.theme.dark": "Oscuro",
  "nav.theme.cycle": "Cambiar tema ({current})",
  "nav.language": "Idioma",
  "nav.language.es": "Español",
  "nav.language.en": "English",
  "nav.language.toggle": "Cambiar idioma ({current})",

  // Rutas
  "route./chat.title": "Chat",
  "route./chat.desc": "Aquí podrás hacer preguntas sobre tus datos en lenguaje natural.",
  "route./modelo-semantico.title": "Modelo semántico",
  "route./modelo-semantico.desc": "Aquí podrás describir tablas, métricas y reglas de seguridad.",
  "route./proveedores-ia.title": "Proveedores de IA",
  "route./proveedores-ia.desc": "Aquí podrás configurar y probar los proveedores de IA.",
  "route./fuentes-de-datos.title": "Fuentes de datos",
  "route./fuentes-de-datos.desc": "Aquí podrás conectar y revisar las bases de datos.",
  "route./integraciones.title": "Integraciones",
  "route./integraciones.desc": "Aquí podrás administrar las API keys de las apps que integran AskYourData.",
  "route./usuarios.title": "Usuarios",
  "route./usuarios.desc": "Aquí podrás administrar usuarios, su rol por fuente y sus atributos.",
  "route./auditoria.title": "Auditoría",
  "route./auditoria.desc": "Aquí podrás revisar quién preguntó qué y qué SQL se ejecutó.",
  "route./evaluacion.title": "Evaluación",
  "route./evaluacion.desc": "Aquí podrás comparar modelos con el set de preguntas de referencia.",
  "empty.nothing": "Todavía no hay nada por mostrar.",

  // Auth
  "auth.loginTitle": "Iniciar sesión",
  "auth.loginSubtitle": "Accede a tu espacio de trabajo para consultar tus bases de datos.",
  "auth.email": "Correo electrónico",
  "auth.password": "Contraseña",
  "auth.showPassword": "Mostrar contraseña",
  "auth.hidePassword": "Ocultar contraseña",
  "auth.submit": "Entrar",
  "auth.submitting": "Entrando…",
  "auth.loginError": "No se pudo iniciar sesión.",
  "auth.brandTagline": "text-to-SQL conversacional · open source",
  "auth.forgotPassword": "¿Olvidaste tu contraseña?",
  "auth.orContinueWith": "o continuar con",
  "auth.social.google": "Continuar con Google",
  "auth.social.github": "Continuar con GitHub",
  "auth.social.microsoft": "Continuar con Microsoft",
  "auth.social.apple": "Continuar con Apple",
  "auth.social.linkedin": "Continuar con LinkedIn",
  "auth.noAccount": "¿No tienes cuenta?",
  "auth.register": "Regístrate",
  "auth.helper.forgotTitle": "Recuperar contraseña",
  "auth.helper.forgotDesc":
    "La gestión y restablecimiento de contraseñas se realiza desde la administración de tu espacio de trabajo. Contacta al administrador de AskYourData para restablecer tu acceso.",
  "auth.helper.registerTitle": "Solicitar acceso",
  "auth.helper.registerDesc":
    "Las cuentas se aprovisionan por invitación de un administrador para garantizar el control de permisos por fuente de datos.",
  "auth.helper.ssoTitle": "Acceso con {provider}",
  "auth.helper.ssoDesc":
    "El inicio de sesión único (SSO) con {provider} requiere que tu organización lo habilite en la configuración de identidad del espacio de trabajo.",
  "auth.helper.close": "Entendido",
  "auth.adminRequiredTitle": "Necesitas permisos de administrador",
  "auth.adminRequiredDesc":
    "Esta pantalla es solo para administradores. Pide acceso a quien administra AskYourData.",
  "auth.heroTitle": "Pregúntale a tus datos.",
  "auth.heroSubtitle":
    "Convierte tu base relacional en gráficos ejecutivos, indicadores y SQL verificado en segundos.",
  "auth.preview.anchorBadge": "Base conectada · Ventas",
  "auth.preview.readOnly": "SQL · Solo lectura",
  "auth.preview.qBranches": "Ventas por sucursal",
  "auth.preview.qTrend": "Tendencia mensual",
  "auth.preview.qProducts": "Top productos",
  "auth.preview.promptBranches": "¿Cuáles fueron las ventas netas por sucursal este trimestre?",
  "auth.preview.promptTrend": "¿Cómo evolucionaron los ingresos en los últimos 6 meses?",
  "auth.preview.promptProducts": "¿Qué categorías lideran el margen bruto este mes?",
  "auth.preview.erTitle": "Diagrama Entidad-Relación",
  "auth.preview.erHint": "Tablas conectadas al modelo semántico",
  "auth.preview.chartTitleBranches": "Ventas netas y tendencia (COP M)",
  "auth.preview.chartTitleTrend": "Evolución mensual de ingresos (COP M)",
  "auth.preview.chartTitleProducts": "Ingresos y margen por categoría (COP M)",
  "auth.preview.kpiNetSales": "Ventas netas",
  "auth.preview.kpiAvgTicket": "Ticket promedio",
  "auth.preview.kpiInvoices": "Facturas",
  "auth.preview.kpiVsPrev": "+12,4% vs trimestre ant.",
  "auth.preview.kpiAvgDelta": "+4,1% por orden",
  "auth.preview.kpiBranches": "6 sucursales activas",
  "auth.preview.kpiYtd": "Ingresos acumulados",
  "auth.preview.kpiYtdDelta": "+18,6% interanual",
  "auth.preview.kpiGrowth": "Crecimiento mensual",
  "auth.preview.kpiGrowthSub": "Junio récord",
  "auth.preview.kpiCustomers": "Clientes activos",
  "auth.preview.kpiCustomersSub": "300 cuentas B2B/B2C",
  "auth.preview.kpiMargin": "Margen bruto",
  "auth.preview.kpiMarginDelta": "+3,2 pts vs meta",
  "auth.preview.kpiUnits": "Unidades vendidas",
  "auth.preview.kpiUnitsSub": "56 referencias activas",
  "auth.preview.kpiTopCat": "Categoría líder",
  "auth.preview.kpiTopCatSub": "Electrónica · 38,6%",
  "auth.preview.pillar1Title": "Tu base relacional",
  "auth.preview.pillar1Desc": "PostgreSQL, SQL Server, MySQL y SQLite",
  "auth.preview.pillar2Title": "SQL verificado",
  "auth.preview.pillar2Desc": "Solo lectura y auditado antes de correr",
  "auth.preview.pillar3Title": "Gráficos al instante",
  "auth.preview.pillar3Desc": "Indicadores, series y tablas por rol",
  "auth.preview.modeMotion": "Animación 16:9 (14s)",
  "auth.preview.modeInteractive": "Diagrama Entidad-Relación",
  "auth.motion.play": "Reproducir",
  "auth.motion.pause": "Pausar",
  "auth.motion.restart": "Reiniciar",
  "auth.motion.camera": "Cámara dinámica",
  "auth.motion.cinema": "Pantalla amplia",
  "auth.motion.fullscreen": "Abrir animación en pantalla amplia 16:9",
  "auth.motion.cinemaTitle": "Arquitectura animada AskYourData (16:9 · 30fps)",
  "auth.motion.cinemaDesc":
    "Flujo secuencial de 14 segundos desde la pregunta en lenguaje natural hasta el servidor SQL y la visualización en chat.",
  "auth.motion.timelineAria": "Línea de tiempo de la animación",
  "auth.motion.export4k": "Exportar 4K · 30fps",
  "auth.motion.rendering": "Grabando {res} ({pct}%)",
  "auth.motion.exportUnsupported":
    "Tu navegador no soporta grabación directa desde lienzo (WebM MediaRecorder).",

  // Chat
  "chat.title": "Chat",
  "chat.conversations": "Conversaciones",
  "chat.conversationsDesc": "Abre, renombra o elimina una conversación",
  "chat.newConversation": "Nueva conversación",
  "chat.hideHistory": "Contraer histórico",
  "chat.showHistory": "Mostrar histórico",
  "chat.loadConversationsError": "No se pudieron cargar las conversaciones.",
  "chat.noConversations": "Aún no hay conversaciones.",
  "chat.openError": "No se pudo abrir la conversación.",
  "chat.rename": "Renombrar {title}",
  "chat.delete": "Eliminar {title}",
  "chat.renameTitle": "Renombrar conversación",
  "chat.renameDesc": "Elige un título que te ayude a encontrarla.",
  "chat.renameLabel": "Título",
  "chat.deleteTitle": "Eliminar conversación",
  "chat.deleteDesc": "Se eliminará «{title}» con todos sus mensajes. No se puede deshacer.",
  "chat.datasource": "Fuente de datos",
  "chat.privacy": "Privacidad: {label}",
  "chat.model": "Modelo de IA",
  "chat.defaultModel": "Modelo por defecto",
  "chat.role": "Rol",
  "chat.myRole": "Rol: el mío",
  "chat.roleNamed": "Rol: {name}",
  "chat.emptyHeading": "¿Qué quieres saber?",
  "chat.emptySubheading": "Pregunta sobre tus datos en lenguaje natural. Algunas ideas:",
  "chat.suggestedQuestions": "Preguntas sugeridas",
  "chat.question": "Pregunta",
  "chat.placeholder": "Pregunta sobre tus datos…",
  "chat.send": "Enviar",
  "chat.cancel": "Cancelar",
  "chat.save": "Guardar",
  "chat.confirmDelete": "Eliminar",
  "chat.thinking": "Pensando…",
  "chat.retry": "Reintentar",
  "chat.clarification": "Aclaración",
  "chat.reasoningAria": "Razonamiento",
  "chat.reasoningLive": "Razonando…",
  "chat.reasoningSummary": "Razonamiento: {summary}",
  "chat.stepOne": "1 paso",
  "chat.stepMany": "{count} pasos",
  "chat.warningOne": "1 advertencia",
  "chat.warningMany": "{count} advertencias",
  "chat.errorOne": "1 error",
  "chat.errorMany": "{count} errores",
  "chat.status.running": "En curso",
  "chat.status.done": "Listo",
  "chat.status.warning": "Advertencia",
  "chat.status.error": "Error",
  "chat.sqlQuery": "Consulta SQL",
  "chat.originCatalog": "Catálogo",
  "chat.originAi": "IA",
  "chat.summaryTable": "Tabla resumida: {name}",
  "chat.roleFilter": "Filtro de rol",
  "chat.readOnly": "Solo lectura",
  "chat.copy": "Copiar",
  "chat.copied": "Copiado",
  "chat.noRows": "La consulta no devolvió filas.",
  "chat.resultAria": "Resultado",
  "chat.resultViewAria": "Vista del resultado",
  "chat.view.kpi": "Tarjeta",
  "chat.view.line": "Línea",
  "chat.view.bar": "Barras",
  "chat.view.table": "Tabla",
  "chat.exportCsv": "Exportar CSV",
  "chat.loadingChart": "Cargando gráfico",
  "chat.truncated": "Mostrando {count} de más filas; exporta o filtra para ver el resto",
  "chat.group.today": "Hoy",
  "chat.group.yesterday": "Ayer",
  "chat.group.last7": "Últimos 7 días",
  "chat.group.older": "Anteriores",
  "chat.privacy.schema": "Solo esquema",
  "chat.privacy.aggregates": "Agregados",
  "chat.privacy.samples": "Con muestras",

  // Modelo semántico
  "semantic.title": "Modelo semántico",
  "semantic.loading": "Cargando…",
  "semantic.datasourcesError": "No se pudieron cargar las fuentes de datos.",
  "semantic.noDatasources": "Aún no hay fuentes de datos: conecta una para describir su modelo.",
  "semantic.adminOnly": "Solo los administradores pueden ver y editar el modelo semántico.",
  "semantic.loadError": "No se pudo cargar el modelo semántico.",
  "semantic.publish": "Publicar",
  "semantic.publishing": "Publicando…",
  "semantic.publishError": "No se pudo publicar el modelo.",
  "semantic.statusUnpublished": "sin versión publicada",
  "semantic.statusDirty": "cambios sin publicar",
  "semantic.statusSaved": "guardado",
  "semantic.reload": "Recargar",
  "semantic.tab.context": "Contexto",
  "semantic.tab.tables": "Tablas",
  "semantic.tab.relations": "Relaciones",
  "semantic.tab.import": "Importar",
  "semantic.tab.metrics": "Métricas",
  "semantic.tab.summary": "Resumidas",
  "semantic.tab.security": "Seguridad",
  "semantic.tab.history": "Historial",

  // Fuentes de datos
  "datasources.title": "Fuentes de datos",
  "datasources.subtitle": "Conecta las bases de datos que AskYourData puede consultar.",
  "datasources.new": "Nueva fuente",
  "datasources.loading": "Cargando fuentes de datos…",
  "datasources.loadError": "No se pudieron cargar las fuentes de datos.",
  "datasources.empty": "Todavía no hay fuentes de datos.",
  "datasources.executes": "Ejecuta",
  "datasources.sqlOnly": "Solo SQL",
  "datasources.managedByConfig": "gestionada por configuración",
  "datasources.lastTest": "Última prueba: {text}",
  "datasources.testConnection": "Probar conexión",
  "datasources.testConnectionAria": "Probar conexión de {name}",
  "datasources.testing": "Probando…",
  "datasources.edit": "Editar",
  "datasources.editDialog": "Editar fuente de datos",
  "datasources.newDialog": "Nueva fuente de datos",
  "datasources.urlNote": "La URL se guarda cifrada y nunca se vuelve a mostrar completa.",

  // Proveedores de IA
  "providers.title": "Proveedores de IA",
  "providers.subtitle": "Configura los modelos que usa AskYourData y pruébalos antes de guardar.",
  "providers.loading": "Cargando proveedores…",
  "providers.loadError": "No se pudieron cargar los proveedores de IA.",
  "providers.configured": "CONFIGURADOS",
  "providers.empty": "Todavía no hay proveedores configurados.",
  "providers.add": "AGREGAR",
  "providers.default": "Predeterminado",
  "providers.untested": "Sin probar",
  "providers.connected": "Conectado · {latency}",
  "providers.withError": "Con error",
  "providers.fallback": "Respaldo {index}",
  "providers.managedByConfig": "gestionado por configuración",
  "providers.testConnection": "Probar conexión",
  "providers.testing": "Probando…",
  "providers.edit": "Editar",

  // Integraciones
  "integrations.title": "Integraciones",
  "integrations.subtitle": "API keys de las aplicaciones que integran AskYourData.",
  "integrations.newKey": "Nueva API key",
  "integrations.loadError": "No se pudieron cargar las API keys.",
  "integrations.empty": "Todavía no hay API keys.",
  "integrations.revoked": "Revocada",
  "integrations.edit": "Editar",
  "integrations.revoke": "Revocar",
  "integrations.snippetsTitle": "Fragmentos para copiar",
  "integrations.snippetsUrl": "Con la URL de esta instalación:",

  // Usuarios
  "users.title": "Usuarios",
  "users.subtitle": "Personas con acceso, su rol en cada fuente y los atributos de sus filtros.",
  "users.new": "Nuevo usuario",
  "users.loadError": "No se pudieron cargar los usuarios.",
  "users.admin": "Administrador",
  "users.noGrants": "Sin acceso a fuentes",
  "users.grantsCount": "{count} fuente(s)",
  "users.permissions": "Permisos",
  "users.delete": "Eliminar",

  // Auditoría
  "audit.title": "Auditoría",
  "audit.subtitle": "Quién preguntó qué, qué SQL se ejecutó, con qué filtros y cuánto costó.",
  "audit.exportCsv": "Exportar CSV",
  "audit.filter": "Filtrar",
  "audit.clear": "Limpiar",
  "audit.empty": "No hay turnos con esos filtros.",
  "audit.viewDetail": "Ver detalle",
  "audit.previous": "Anterior",
  "audit.next": "Siguiente",

  // Evaluación
  "evals.title": "Evaluación",
  "evals.subtitle":
    "Corre el set de preguntas de referencia con cada proveedor y compara exactitud, costo y latencia.",
  "evals.adminOnly": "Solo los administradores pueden evaluar modelos.",
  "evals.selectProviders": "Proveedores a evaluar",
  "evals.noProviders": "Aún no hay proveedores configurados.",
  "evals.maxCalls": "Tope de llamadas",
  "evals.run": "Lanzar evaluación",
  "evals.running": "Evaluando…",
} as const;

export type TranslationKey = keyof typeof es;

const en: Record<TranslationKey, string> = {
  // Navigation & layout
  "nav.principal": "Main",
  "nav.openMenu": "Open menu",
  "nav.menuTitle": "Menu",
  "nav.menuDesc": "Main navigation",
  "nav.collapseMenu": "Collapse menu",
  "nav.expandMenu": "Expand menu",
  "nav.logout": "Sign out",
  "nav.preferences": "Preferences",
  "nav.theme": "Theme",
  "nav.theme.system": "System",
  "nav.theme.light": "Light",
  "nav.theme.dark": "Dark",
  "nav.theme.cycle": "Switch theme ({current})",
  "nav.language": "Language",
  "nav.language.es": "Español",
  "nav.language.en": "English",
  "nav.language.toggle": "Switch language ({current})",

  // Routes
  "route./chat.title": "Chat",
  "route./chat.desc": "Ask questions about your data in natural language.",
  "route./modelo-semantico.title": "Semantic model",
  "route./modelo-semantico.desc": "Describe tables, metrics, and security rules.",
  "route./proveedores-ia.title": "AI providers",
  "route./proveedores-ia.desc": "Configure and test AI providers.",
  "route./fuentes-de-datos.title": "Data sources",
  "route./fuentes-de-datos.desc": "Connect and inspect your databases.",
  "route./integraciones.title": "Integrations",
  "route./integraciones.desc": "Manage API keys for apps integrating AskYourData.",
  "route./usuarios.title": "Users",
  "route./usuarios.desc": "Manage users, roles per data source, and filter attributes.",
  "route./auditoria.title": "Audit",
  "route./auditoria.desc": "Inspect who asked what and which SQL queries were executed.",
  "route./evaluacion.title": "Evaluation",
  "route./evaluacion.desc": "Compare models against the benchmark question set.",
  "empty.nothing": "Nothing to show yet.",

  // Auth
  "auth.loginTitle": "Sign in",
  "auth.loginSubtitle": "Access your workspace to query your connected databases.",
  "auth.email": "Email",
  "auth.password": "Password",
  "auth.showPassword": "Show password",
  "auth.hidePassword": "Hide password",
  "auth.submit": "Sign in",
  "auth.submitting": "Signing in…",
  "auth.loginError": "Could not sign in.",
  "auth.brandTagline": "conversational text-to-SQL · open source",
  "auth.forgotPassword": "Forgot your password?",
  "auth.orContinueWith": "or continue with",
  "auth.social.google": "Continue with Google",
  "auth.social.github": "Continue with GitHub",
  "auth.social.microsoft": "Continue with Microsoft",
  "auth.social.apple": "Continue with Apple",
  "auth.social.linkedin": "Continue with LinkedIn",
  "auth.noAccount": "Don't have an account?",
  "auth.register": "Sign up",
  "auth.helper.forgotTitle": "Reset password",
  "auth.helper.forgotDesc":
    "Password management and resets are handled by your workspace administrator. Contact your AskYourData admin to restore access.",
  "auth.helper.registerTitle": "Request workspace access",
  "auth.helper.registerDesc":
    "Accounts are provisioned by an administrator to enforce data source permissions and row-level security.",
  "auth.helper.ssoTitle": "Sign in with {provider}",
  "auth.helper.ssoDesc":
    "Single sign-on (SSO) with {provider} must be enabled by your organization's workspace administrator.",
  "auth.helper.close": "Got it",
  "auth.adminRequiredTitle": "Administrator permissions required",
  "auth.adminRequiredDesc":
    "This page is for administrators only. Request access from your AskYourData administrator.",
  "auth.heroTitle": "Ask your data anything.",
  "auth.heroSubtitle":
    "Turn your relational database into executive charts, KPIs, and verified SQL in seconds.",
  "auth.preview.anchorBadge": "Connected DB · Sales",
  "auth.preview.readOnly": "SQL · Read-only",
  "auth.preview.qBranches": "Sales by branch",
  "auth.preview.qTrend": "Monthly trend",
  "auth.preview.qProducts": "Top products",
  "auth.preview.promptBranches": "What were net sales by branch this quarter?",
  "auth.preview.promptTrend": "How did revenue evolve over the last 6 months?",
  "auth.preview.promptProducts": "Which categories lead gross margin this month?",
  "auth.preview.erTitle": "Entity-Relationship Diagram",
  "auth.preview.erHint": "Tables mapped to semantic model",
  "auth.preview.chartTitleBranches": "Net sales & trend (COP M)",
  "auth.preview.chartTitleTrend": "Monthly revenue trajectory (COP M)",
  "auth.preview.chartTitleProducts": "Revenue & margin by category (COP M)",
  "auth.preview.kpiNetSales": "Net sales",
  "auth.preview.kpiAvgTicket": "Avg. ticket",
  "auth.preview.kpiInvoices": "Invoices",
  "auth.preview.kpiVsPrev": "+12.4% vs prev. quarter",
  "auth.preview.kpiAvgDelta": "+4.1% per order",
  "auth.preview.kpiBranches": "6 active branches",
  "auth.preview.kpiYtd": "Cumulative revenue",
  "auth.preview.kpiYtdDelta": "+18.6% YoY",
  "auth.preview.kpiGrowth": "Monthly growth",
  "auth.preview.kpiGrowthSub": "Record June",
  "auth.preview.kpiCustomers": "Active customers",
  "auth.preview.kpiCustomersSub": "300 accounts",
  "auth.preview.kpiMargin": "Gross margin",
  "auth.preview.kpiMarginDelta": "+3.2 pts vs target",
  "auth.preview.kpiUnits": "Units sold",
  "auth.preview.kpiUnitsSub": "56 active SKUs",
  "auth.preview.kpiTopCat": "Top category",
  "auth.preview.kpiTopCatSub": "Electronics · 38.6%",
  "auth.preview.pillar1Title": "Relational database",
  "auth.preview.pillar1Desc": "PostgreSQL, SQL Server, MySQL & SQLite",
  "auth.preview.pillar2Title": "Verified SQL",
  "auth.preview.pillar2Desc": "Read-only and audited before execution",
  "auth.preview.pillar3Title": "Instant visuals",
  "auth.preview.pillar3Desc": "Role-scoped KPIs, charts, and tables",
  "auth.preview.modeMotion": "16:9 Animation (14s)",
  "auth.preview.modeInteractive": "Entity-Relationship Diagram",
  "auth.motion.play": "Play",
  "auth.motion.pause": "Pause",
  "auth.motion.restart": "Restart",
  "auth.motion.camera": "Dynamic camera",
  "auth.motion.cinema": "Wide view",
  "auth.motion.fullscreen": "Open 16:9 wide animation view",
  "auth.motion.cinemaTitle": "AskYourData Animated Architecture (16:9 · 30fps)",
  "auth.motion.cinemaDesc":
    "14-second sequential flow from natural language question to SQL engine, database server, and live chart.",
  "auth.motion.timelineAria": "Animation timeline",
  "auth.motion.export4k": "Export 4K · 30fps",
  "auth.motion.rendering": "Recording {res} ({pct}%)",
  "auth.motion.exportUnsupported":
    "Your browser does not support direct canvas WebM recording.",

  // Chat
  "chat.title": "Chat",
  "chat.conversations": "Conversations",
  "chat.conversationsDesc": "Open, rename, or delete a conversation",
  "chat.newConversation": "New conversation",
  "chat.hideHistory": "Collapse history",
  "chat.showHistory": "Show history",
  "chat.loadConversationsError": "Could not load conversations.",
  "chat.noConversations": "No conversations yet.",
  "chat.openError": "Could not open the conversation.",
  "chat.rename": "Rename {title}",
  "chat.delete": "Delete {title}",
  "chat.renameTitle": "Rename conversation",
  "chat.renameDesc": "Choose a title that helps you find it later.",
  "chat.renameLabel": "Title",
  "chat.deleteTitle": "Delete conversation",
  "chat.deleteDesc": "“{title}” and all its messages will be deleted. This cannot be undone.",
  "chat.datasource": "Data source",
  "chat.privacy": "Privacy: {label}",
  "chat.model": "AI model",
  "chat.defaultModel": "Default model",
  "chat.role": "Role",
  "chat.myRole": "Role: mine",
  "chat.roleNamed": "Role: {name}",
  "chat.emptyHeading": "What would you like to know?",
  "chat.emptySubheading": "Ask about your data in natural language. Some ideas:",
  "chat.suggestedQuestions": "Suggested questions",
  "chat.question": "Question",
  "chat.placeholder": "Ask about your data…",
  "chat.send": "Send",
  "chat.cancel": "Cancel",
  "chat.save": "Save",
  "chat.confirmDelete": "Delete",
  "chat.thinking": "Thinking…",
  "chat.retry": "Retry",
  "chat.clarification": "Clarification",
  "chat.reasoningAria": "Reasoning",
  "chat.reasoningLive": "Reasoning…",
  "chat.reasoningSummary": "Reasoning: {summary}",
  "chat.stepOne": "1 step",
  "chat.stepMany": "{count} steps",
  "chat.warningOne": "1 warning",
  "chat.warningMany": "{count} warnings",
  "chat.errorOne": "1 error",
  "chat.errorMany": "{count} errors",
  "chat.status.running": "Running",
  "chat.status.done": "Done",
  "chat.status.warning": "Warning",
  "chat.status.error": "Error",
  "chat.sqlQuery": "SQL Query",
  "chat.originCatalog": "Catalog",
  "chat.originAi": "AI",
  "chat.summaryTable": "Summary table: {name}",
  "chat.roleFilter": "Role filter",
  "chat.readOnly": "Read-only",
  "chat.copy": "Copy",
  "chat.copied": "Copied",
  "chat.noRows": "The query returned no rows.",
  "chat.resultAria": "Result",
  "chat.resultViewAria": "Result view",
  "chat.view.kpi": "Card",
  "chat.view.line": "Line",
  "chat.view.bar": "Bars",
  "chat.view.table": "Table",
  "chat.exportCsv": "Export CSV",
  "chat.loadingChart": "Loading chart",
  "chat.truncated": "Showing {count} of more rows; export or filter to see the rest",
  "chat.group.today": "Today",
  "chat.group.yesterday": "Yesterday",
  "chat.group.last7": "Last 7 days",
  "chat.group.older": "Older",
  "chat.privacy.schema": "Schema only",
  "chat.privacy.aggregates": "Aggregates",
  "chat.privacy.samples": "With samples",

  // Semantic model
  "semantic.title": "Semantic model",
  "semantic.loading": "Loading…",
  "semantic.datasourcesError": "Could not load data sources.",
  "semantic.noDatasources": "No data sources yet: connect one to describe its model.",
  "semantic.adminOnly": "Only administrators can view and edit the semantic model.",
  "semantic.loadError": "Could not load the semantic model.",
  "semantic.publish": "Publish",
  "semantic.publishing": "Publishing…",
  "semantic.publishError": "Could not publish the model.",
  "semantic.statusUnpublished": "no published version",
  "semantic.statusDirty": "unpublished changes",
  "semantic.statusSaved": "saved",
  "semantic.reload": "Reload",
  "semantic.tab.context": "Context",
  "semantic.tab.tables": "Tables",
  "semantic.tab.relations": "Relations",
  "semantic.tab.import": "Import",
  "semantic.tab.metrics": "Metrics",
  "semantic.tab.summary": "Summary tables",
  "semantic.tab.security": "Security",
  "semantic.tab.history": "History",

  // Data sources
  "datasources.title": "Data sources",
  "datasources.subtitle": "Connect the databases that AskYourData can query.",
  "datasources.new": "New source",
  "datasources.loading": "Loading data sources…",
  "datasources.loadError": "Could not load data sources.",
  "datasources.empty": "No data sources yet.",
  "datasources.executes": "Executes",
  "datasources.sqlOnly": "SQL only",
  "datasources.managedByConfig": "managed by config",
  "datasources.lastTest": "Last test: {text}",
  "datasources.testConnection": "Test connection",
  "datasources.testConnectionAria": "Test connection for {name}",
  "datasources.testing": "Testing…",
  "datasources.edit": "Edit",
  "datasources.editDialog": "Edit data source",
  "datasources.newDialog": "New data source",
  "datasources.urlNote": "The URL is stored encrypted and never shown in full again.",

  // AI Providers
  "providers.title": "AI providers",
  "providers.subtitle": "Configure the models AskYourData uses and test them before saving.",
  "providers.loading": "Loading providers…",
  "providers.loadError": "Could not load AI providers.",
  "providers.configured": "CONFIGURED",
  "providers.empty": "No configured providers yet.",
  "providers.add": "ADD",
  "providers.default": "Default",
  "providers.untested": "Untested",
  "providers.connected": "Connected · {latency}",
  "providers.withError": "With error",
  "providers.fallback": "Fallback {index}",
  "providers.managedByConfig": "managed by config",
  "providers.testConnection": "Test connection",
  "providers.testing": "Testing…",
  "providers.edit": "Edit",

  // Integrations
  "integrations.title": "Integrations",
  "integrations.subtitle": "API keys for applications integrating AskYourData.",
  "integrations.newKey": "New API key",
  "integrations.loadError": "Could not load API keys.",
  "integrations.empty": "No API keys yet.",
  "integrations.revoked": "Revoked",
  "integrations.edit": "Edit",
  "integrations.revoke": "Revoke",
  "integrations.snippetsTitle": "Copyable snippets",
  "integrations.snippetsUrl": "Using this installation URL:",

  // Users
  "users.title": "Users",
  "users.subtitle": "Users with access, their role per data source, and filter attributes.",
  "users.new": "New user",
  "users.loadError": "Could not load users.",
  "users.admin": "Administrator",
  "users.noGrants": "No data source access",
  "users.grantsCount": "{count} source(s)",
  "users.permissions": "Permissions",
  "users.delete": "Delete",

  // Audit
  "audit.title": "Audit",
  "audit.subtitle": "Who asked what, which SQL ran, with what filters, and at what cost.",
  "audit.exportCsv": "Export CSV",
  "audit.filter": "Filter",
  "audit.clear": "Clear",
  "audit.empty": "No turns match those filters.",
  "audit.viewDetail": "View detail",
  "audit.previous": "Previous",
  "audit.next": "Next",

  // Evaluation
  "evals.title": "Evaluation",
  "evals.subtitle":
    "Run the benchmark question set across providers and compare accuracy, cost, and latency.",
  "evals.adminOnly": "Only administrators can evaluate models.",
  "evals.selectProviders": "Providers to evaluate",
  "evals.noProviders": "No configured providers yet.",
  "evals.maxCalls": "Max calls",
  "evals.run": "Start evaluation",
  "evals.running": "Evaluating…",
};

const DICTIONARIES: Record<Locale, Record<TranslationKey, string>> = { es, en };

export type TranslateFn = (key: TranslationKey, params?: Record<string, string | number>) => string;

interface I18nContextValue {
  locale: Locale;
  setLocale: (next: Locale) => void;
  toggleLocale: () => void;
  t: TranslateFn;
}

function readStoredLocale(): Locale {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (raw === "es" || raw === "en") return raw;
  } catch {
    // Ignorar errores de almacenamiento.
  }
  return "es";
}

function formatMessage(
  dict: Record<TranslationKey, string>,
  key: TranslationKey,
  params?: Record<string, string | number>,
): string {
  const template = dict[key] ?? es[key] ?? key;
  if (!params) return template;
  return template.replace(/\{(\w+)\}/g, (_match, name: string) =>
    params[name] !== undefined ? String(params[name]) : `{${name}}`,
  );
}

const I18nContext = createContext<I18nContextValue | null>(null);

export function I18nProvider({ children }: { children: ReactNode }) {
  const [locale, setLocaleState] = useState<Locale>(readStoredLocale);

  useEffect(() => {
    if (typeof document !== "undefined") {
      document.documentElement.lang = locale;
    }
  }, [locale]);

  const setLocale = useCallback((next: Locale) => {
    setLocaleState(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // Ignorar si localStorage no está disponible.
    }
  }, []);

  const toggleLocale = useCallback(() => {
    setLocale(locale === "es" ? "en" : "es");
  }, [locale, setLocale]);

  const t = useCallback<TranslateFn>(
    (key, params) => formatMessage(DICTIONARIES[locale], key, params),
    [locale],
  );

  const value = useMemo(
    () => ({ locale, setLocale, toggleLocale, t }),
    [locale, setLocale, toggleLocale, t],
  );

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}

const defaultT: TranslateFn = (key, params) => formatMessage(es, key, params);

export function useI18n(): I18nContextValue {
  const ctx = useContext(I18nContext);
  if (ctx) return ctx;
  return {
    locale: "es",
    setLocale: () => undefined,
    toggleLocale: () => undefined,
    t: defaultT,
  };
}
