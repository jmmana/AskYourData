# Changelog

Formato basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/); las versiones siguen [SemVer](https://semver.org/lang/es/).

## [Sin publicar]

### Cambiado

- El diagrama de tablas y el de la consulta se dibujan con WarUI 2.1.0 y dejan de usar React Flow; la página inicial pesa unos 22 KB menos comprimida. Se conservan las posiciones, los lados y las líneas que ya se habían guardado.
- Una línea se puede doblar en varios puntos, no solo en uno. Cada línea lleva el color de su tabla de origen y la flecha, el de destino; antes era un degradado con puntos que la recorrían.
- El diagrama trae una barra de zoom. El minimapa muestra las tablas de un solo color.

### Corregido

- Con muchas tablas, la fila de accesos rápidos del diagrama se desplaza. Antes se salía de la pantalla y a las últimas no se llegaba.
- La imagen exportada ya no corta la etiqueta de una tabla que se une a sí misma.

- «¿Qué día se vendió más?» compara días completos. A veces la IA elegía el registro más alto, que puede ser de una sola sucursal. Se detecta por la forma de la consulta y vale para cualquier base.
- Al preguntar por días, una columna que guarda la hora se agrupa por el día. Antes cada segundo era un grupo distinto.

### Documentación

- GIF nuevo con el recorrido completo de la app, en los dos README, y diagrama del proceso al día.

## [1.4.1] - 2026-12-23

Exactitud en bases recién conectadas, sin modelo revisado a mano. Varias comprobaciones solo funcionaban con las demos, porque dependían de datos que el modelo automático no trae. Con `gemma4:31b` y dos bases de prueba en SQLite ajenas a las demos, una clínica pasa de 54 de 96 respuestas correctas a 72 de 72 y un hotel, de 36 a 70 de 72; esas dos bases sirvieron para encontrar los fallos, así que otra puede dar menos. Las demos siguen en 102 de 102 (omnicanal) y 142 de 143 («Ventas»). Si la base no declara llaves foráneas, las preguntas por jerarquía («por gerente regional») siguen fallando. No hay migraciones.

### Añadido

- Si un filtro busca un texto que la columna no tiene («perro» donde la base dice `Dog`), se busca su equivalente y la respuesta lo dice; si no hay uno claro, se pregunta con los valores reales. Antes respondía 0. A la IA no se le envían los valores de la base.
- «Por gerente regional» también funciona sin declarar los cargos en el modelo, si la tabla tiene la llave foránea a sí misma.

### Corregido

- El modelo automático no decía qué era cada columna, y por eso no se corregían mayúsculas, tildes ni plurales. Ahora se deduce del tipo y de las llaves, también en las fuentes ya conectadas.
- «Hasta el 31 de diciembre» incluye todo ese día cuando la columna guarda la hora.
- La IA recibe ya calculadas las fechas del período de la pregunta: «el trimestre pasado» salía con otros meses o vacío.
- Una consulta que ordena por un total sin agrupar se corrige: elegía una fila cualquiera.
- «Ventas por gerente regional» ya no pregunta por otro desglose cuando la IA escribe el nivel tal cual en vez de una columna.
- «El año pasado» y «el mes pasado» se corrigen cuando la IA los calcula restando a la fecha de hoy: daba los últimos 12 meses o 30 días, sin avisar.

## [1.4.0] - 2026-12-23

Más control sobre las cuentas y los datos: verificación en dos pasos, contraseña recuperable por correo, tableros que llegan al buzón y retención de la auditoría a elección. Tiene tres migraciones (`0018`, `0019` y `0020`), que solo agregan tablas y un índice; no hay cambios incompatibles en la API. El correo es opcional y se configura con variables (`docs/DESPLIEGUE.md`); se probó con un servidor SMTP local, no con Gmail ni Microsoft 365. Con `gemma4:31b` y las dependencias nuevas, en una corrida, la demo omnicanal acierta 100 de 102 preguntas (la 1.3.2, 102) y «Ventas», 142 de 143, igual que antes.

### Añadido

- Elegir cuánto tiempo se guarda la auditoría, en Auditoría → Retención. Hay un plazo para los turnos y otro para el texto enviado a la IA, que es lo que más ocupa. Mientras nadie elija un plazo se guarda todo, como hasta ahora. Añade la migración `0018` y las rutas `/api/v1/audit/retention`.
- Verificación en dos pasos para quien entra con contraseña, con códigos de recuperación. Cada persona la activa desde el pie del menú, y un administrador puede quitársela a quien perdió su teléfono. Añade la migración `0019`.
- Correo saliente por SMTP y, con él, «¿Olvidaste tu contraseña?»: envía un enlace que vence en 30 minutos y sirve una vez. Sin servidor de correo todo sigue como antes.
- Recibir un tablero por correo cada día, semana o mes, en Tableros → Enviar por correo. Llega solo a quien lo programa, con sus permisos y sin usar IA. Añade la migración `0020` y las rutas `/api/v1/dashboards/{id}/schedule`.

### Cambiado

- Dependencias al día, entre ellas FastAPI 0.168, LiteLLM 1.114, sqlglot 30.41 y cryptography 51.
- El orquestador del turno y el diagrama de tablas están divididos por propósito, sin cambios de comportamiento. Desde ahora el CI no admite archivos de código nuevos de más de 300 líneas, y los que ya se pasaban solo pueden encoger.

### Corregido

- «Ventas por gerente regional» también se corrige cuando la IA une los niveles de más o de menos con `LEFT JOIN`.

## [1.3.2] - 2026-12-23

Dos correcciones de exactitud. Con `gemma4:31b`, en una corrida, la demo omnicanal acierta 102 de 102 preguntas (la 1.3.1, 101) y «Ventas», 142 de 143. No hay migraciones.

### Corregido

- «¿Cuántos productos están bajo el mínimo?» cuenta cada producto una vez. A veces contaba filas de inventario, y un producto en tres bodegas sumaba tres.
- «Ventas en línea» y «ventas por internet» usan el canal `ONLINE` sin preguntar cuál es.

## [1.3.1] - 2026-12-23

Corrige respuestas que daban una cifra equivocada sin avisar y actualiza el guardián de SQL. Con `gemma4:31b`, en una corrida, la demo omnicanal acierta 101 de 102 preguntas (la 1.3.0, 99) y «Ventas», 142 de 143. No hay migraciones.

### Cambiado

- sqlguardllm pasa de la 1.1.0 a la 1.2.2 (`>=1.2,<2`). El guardián decide igual: lo nuevo de esa versión es opcional y no se activa.
- Al comparar una cifra con su meta o su presupuesto, la consulta muestra las dos y el porcentaje. Antes a veces salía solo el porcentaje, o una proporción como 1,15.

### Corregido

- «Ventas por gerente regional» también se corrige cuando la IA desglosa por vendedor, sube niveles de menos o de más, o responde por región.
- Si la IA elige una métrica que el rol no ve, el chat avisa que ese dato no está disponible. Antes salía como un error.
- Una consulta con un total y una columna sin agrupar se corrige o se rechaza. SQLite la aceptaba y daba el total de todas las tiendas con el nombre de una sola.
- El período se vuelve a revisar después de corregir una consulta: «octubre» podía sumar los octubres de todos los años. Si no se puede confirmar, la respuesta pide revisar las fechas.

## [1.3.0] - 2026-12-23

Una demo más grande, una auditoría que muestra qué se envió a la IA y menos respuestas equivocadas. Con `gemma4:31b`, la demo omnicanal de 26 tablas acierta 99 de 102 preguntas en una corrida. Al actualizar se aplica una migración de la base de la aplicación (`0017`); haz antes una copia de seguridad.

### Añadido

- La demo «Comercio omnicanal» pasa de 18 a 26 tablas y de 16 a 24 métricas: órdenes de compra, envíos, garantías, casos de soporte, encuestas y gastos. Las empresas ahora también compran en tienda y en línea. Si ya la tenías cargada, elimina su fuente y cárgala otra vez para ver las tablas nuevas.
- Pestaña «Enviado a la IA» en el detalle de la auditoría: el texto de cada llamada, con el modelo semántico incluido. No guarda filas, cifras ni otros valores de la base; donde iban queda un aviso. Los turnos anteriores no lo tienen. Añade la migración `0017` y la ruta `GET /api/v1/audit/{id}/prompts`.

### Cambiado

- Cuando se pide algo que no se hace, como cambiar o borrar datos, el chat lo muestra como un aviso con su icono y no como una respuesta más; el paso sale en advertencia. El evento `answer` trae `refused: true`, y `POST /chat` también.
- La auditoría marca como «Rechazado» esos turnos y dice por qué: «Pidió cambiar datos», «Pidió un dato oculto» o «Ajeno a los datos». Antes salían como «Correcto». El color va como un semáforo: verde lo respondido, amarillo lo ajeno a los datos y rojo lo que conviene revisar. Ese estado ahora se llama «Completado», porque no juzga si la respuesta acierta. Los turnos ya registrados no cambian: la pantalla muestra los que se rechazaron en amarillo y sin motivo.
- La auditoría ocupa una línea por turno. La fuente, el costo y lo demás están en el detalle, ahora con pestañas y sin salirse de la ventana.

### Corregido

- Con SQLite, varias personas pueden preguntar a la vez. Un turno mantenía abierta la escritura en la base de la aplicación mientras respondía la IA; si otro esperaba más de 5 segundos, fallaba con un error interno.
- Un porcentaje o una proporción ya no sale en 0 cuando la IA divide dos enteros en SQLite, PostgreSQL o SQL Server: el SQL conserva los decimales.
- Un desglose que la métrica no admite ya no se pierde: «unidades devueltas por motivo y proveedor» salía solo por motivo cuando la IA cambiaba el proveedor por la marca.
- En el diagrama de una consulta SQL ya se pueden arrastrar las tablas. Las tablas se acomodan por niveles según sus uniones, en un modal más grande; antes iban todas en una fila y, con muchas, no se leían. Este diagrama y el del esquema dejan un margen al abrirse.
- Cuando la IA muestra el nombre de una cosa con el título de otra, como el producto en la columna «proveedor», la consulta se corrige o se rechaza en vez de responder con datos equivocados.
- Un estado escrito en otro género encuentra su valor real: «APROBADO» busca `APROBADA`. Solo en columnas con pocas categorías.
- Pedir varias cifras y ordenar por una de ellas ya no termina en un error de plan: la IA recibe el motivo y lo intenta otra vez.
- Preguntar por una cifra que ninguna métrica mide, como las existencias de hoy, ya no pide un período ni usa la métrica más parecida («Salidas de inventario»): se consulta la columna.
- Si alguien pregunta por una tabla que su rol no ve, el agente dice que no está disponible. Antes podía responder con otra parecida: pedían los proveedores y listaba los productos. Los datos ocultos no se mostraban.
- Si se pide filtrar por algo que no está en el modelo («proveedores activos»), la IA recibe la instrucción de decir qué falta, en vez de responder sin ese filtro.

## [1.2.0] - 2026-12-22

Más de una persona puede usar la aplicación con comodidad: tableros compartidos, entrada con Google o Microsoft, contraseñas propias y notas del modelo que la IA lee. Al actualizar se aplican tres migraciones de la base de la aplicación (`0014` a `0016`); haz antes una copia de seguridad.

### Añadido

- Compartir un tablero con los demás usuarios. Lo ven sin poder cambiarlo, y cada persona ve solo los datos que sus permisos le dejan ver. Añade la migración `0014`.
- Entrar con Google, Microsoft u otro proveedor OpenID Connect, si se configura ([guía](docs/DESPLIEGUE.md#entrar-con-google-o-microsoft)). No crea usuarios: solo entra quien ya está dado de alta. Añade la migración `0015`.
- Cambiar la contraseña propia desde el menú, sin depender de quien administra. Añade la migración `0016`.
- Editar un usuario: correo, contraseña nueva y si administra. Antes había que usar la API.
- Panel de notas, comentarios y disposiciones guardadas en el diagrama del modelo. Antes solo estaban en la API. Cada comentario trae en `author` el correo de quien lo escribió.

### Cambiado

- La pantalla de entrada muestra solo las formas de entrar configuradas. Antes tenía cinco botones (Google, GitHub, Microsoft, Apple y LinkedIn) que no hacían nada.

### Corregido

- Las fechas de la API llevan siempre la zona (`Z`). Con SQLite llegaban sin ella y el navegador las mostraba en UTC como si fueran hora local: en Colombia, 5 horas adelantadas en el historial, la auditoría, las versiones del modelo y las integraciones.
- Las notas del modelo llegan a la IA en cada pregunta. Antes se guardaban, pero la IA nunca las recibía.
- Quien no administra ya no ve el botón del diagrama, que siempre le salía vacío.
- La moneda sale solo en las cifras de dinero: «Número de facturas» ya no se muestra con signo de pesos. Los porcentajes llevan `%`.
- Quien no administra, y quien usa el chat embebido, también ve la moneda del modelo. Antes solo la veía quien administra. El evento `result` trae `format`, `currency` y `locale`.

### Seguridad

- La lista de fuentes de datos muestra a cada persona solo aquellas en las que tiene permiso. Antes, cualquier usuario con sesión veía el nombre, el servidor y la base de todas (sin usuario ni contraseña). Sin acceso a ninguna, el chat explica qué hacer.
- Cambiar una contraseña cierra las sesiones abiertas de ese usuario, también si la cambia quien administra. Antes seguían abiertas hasta 7 días sin uso.
- Un error en las variables de entorno ya no escribe sus valores en el registro del arranque; podían incluir secretos.
- Al cerrar sesión y entrar con otra cuenta en la misma pestaña se descartan los datos ya cargados; antes podían verse un momento los de la cuenta anterior.

## [1.1.3] - 2026-12-22

Corrige respuestas que daban una cifra vacía o de otra cosa sin avisar. Con `gemma4:31b`, la exactitud queda como en la 1.1.2: «Ventas», 142 y 143 de 143 preguntas en dos corridas; omnicanal, 88 y 88 de 90.

### Corregido

- Una lista con nombres incompletos («Chipichape y Buenavista») usa los nombres reales; antes esas tiendas quedaban fuera del total sin avisar. Si un nombre es dudoso, se pregunta solo por ese.
- «¿Qué día de 2025 se vendió más?» ya no responde a veces con el total del año.
- «Ventas por gerente regional» también se corrige cuando la IA propone de entrada una consulta a la medida que no sube por la jerarquía. Lo corrige el programa, sin usar IA.
- «Facturas pendientes» ya no se calcula con una métrica que solo cuenta las pagadas, que daba un total vacío.
- «La tienda de Bogotá» pregunta siempre cuál. Si la IA ya filtraba por tienda, sumaba todas las de la ciudad sin avisar.
- Tras elegir una tienda, el agente ya no vuelve a preguntar cuál si la IA había filtrado también por la ciudad.

## [1.1.2] - 2026-12-22

Más aciertos en las consultas a la medida. Con `gemma4:31b`, la demo «Ventas» acierta 142 de 143 preguntas en dos corridas (99,3 %; la 1.1.1, 139 y 139). La omnicanal, 89 y 88 de 90 (98,9 % y 97,8 %; la 1.1.1, 88 y 86).

### Cambiado

- «¿Cuál es el producto más caro?» muestra también el precio. Vale para cualquier consulta a la medida que elige las primeras filas por una cifra o una fecha.

### Corregido

- Una consulta a la medida que olvida el período de la pregunta o usa otro año («en octubre» con fechas de 2025) se corrige antes de ejecutarla.
- «Ventas por gerente regional» desglosa por esas personas: el programa cuenta en la base los niveles de la jerarquía, que la IA contaba mal. Si la IA propone de entrada una consulta a la medida, todavía puede fallar.
- «Ventas por color» ofrece los desgloses disponibles en vez de decir solo que no se puede.

## [1.1.1] - 2026-12-22

Menos cifras falsas en las preguntas difíciles. Con `gemma4:31b`, la demo omnicanal acierta 88 y 86 de 90 preguntas en dos corridas (97,8 % y 95,6 %; la 1.1.0, 80 y 83). «Ventas» sigue igual: 139 de 143 en las dos.

### Corregido

- Cifras falsas en las consultas a la medida que escribe la IA:
  - una unión entre identificadores de cosas distintas (`producto_id = categoria_id`) se rechaza y se corrige;
  - un texto con otras mayúsculas o tildes (`'director comercial'`) se cambia por el valor real de la base, sin usar IA;
  - `CURRENT_DATE` y `DATE('now')` usan el día en la zona horaria del modelo, no el reloj de la base;
  - dividir dos totales enteros conserva los decimales en SQLite, PostgreSQL y SQL Server.
- Al pedir un dato oculto (cédula, correo), el agente responde que no está disponible en vez de mostrar otro dato. Lo reconoce por el nombre o los sinónimos de la columna.
- «Ventas por gerente regional» ya no filtra por el cargo, que daba un total vacío: se pide a la IA una consulta que suba por la jerarquía y, si no la da, se ofrecen los desgloses disponibles. Con `gemma4:31b` esta pregunta todavía no sale bien.
- Demo omnicanal: los descuentos por campaña ya no traen una fila vacía.

## [1.1.0] - 2026-12-22

Preguntas guardadas y tableros, sin gastar IA. Con `gemma4:31b`, la demo «Ventas» acierta 139 de 143 preguntas (97,2 %) en dos corridas; la omnicanal, 80 y 83 de 90 (88,9 % y 92,2 %), por debajo de las 85 y 83 de la 1.0.2. Entre corridas de una misma versión varía 2 o 3 preguntas.

### Añadido

- Guardar una pregunta y repetirla con un clic desde la barra lateral, sin usar IA: el período se pone al día y se aplican los permisos del momento. Añade la migración `0012`.
- Tableros: hasta 12 preguntas guardadas juntas, con los datos del momento y sin usar IA. Los paneles no llenan la lista de conversaciones. Añade la migración `0013`.

### Cambiado

- «Ventas en Bogotá» suma todas las tiendas de la ciudad. El agente pregunta cuál solo si piden una («la tienda de Bogotá»).
- Repetir una pregunta guardada se cuenta aparte de los turnos del chat, con seis veces sus máximos.

## [1.0.2] - 2026-12-22

El inicio rápido del README vuelve a arrancar. Con `gemma4:31b`, la demo «Ventas» acierta 136 de 141 preguntas (96,5 %) y la omnicanal 85 de 90 (94,4 %), en una corrida.

### Añadido

- Valorar cada respuesta del chat con 👍 o 👎 y contar qué falló. Quien administra lo ve, filtra y exporta desde la auditoría. Añade la migración `0011`.

### Cambiado

- Si la pregunta usa una palabra que el modelo declara en dos métricas («¿cuánto facturé?»), el agente pregunta cuál en vez de elegir una. Se activa solo con sinónimos repetidos en el modelo semántico.
- Si piden un desglose que la métrica no admite, pero la columna existe, el agente intenta responder con SQL antes de preguntar.
- Un valor que la IA puso en la columna equivocada («mayoristas» como segmento en vez de canal) se busca en las demás dimensiones de la métrica antes de preguntar.

### Corregido

- El inicio rápido del README no arrancaba: `.env.example` traía `ASKYOURDATA_DATABASE_URL` vacía y el contenedor se reiniciaba sin parar con «unable to open database file». Una variable vacía cuenta ahora como no definida. En la 1.0.0 y la 1.0.1 se evita borrando esa línea de `.env`.
- `.env.example` ya no trae un administrador con una clave conocida. **Si copiaste el archivo sin cambiar `ASKYOURDATA_ADMIN_PASSWORD`, cambia la clave de esa cuenta.**
- `docker compose up` del inicio rápido espera a que la app esté lista antes de seguir.

## [1.0.1] - 2026-12-22

Correcciones de la v1.0.0. **Efecto al actualizar:** quien pase de 20 turnos por minuto o 500 al día desde la app verá un rechazo. Se ajusta con `ASKYOURDATA_LIMIT_TURNS_PER_MINUTE` y `ASKYOURDATA_LIMIT_TURNS_PER_DAY`; `0` lo desactiva.

### Seguridad

- Se quita el servidor de Node de la raíz (`npm run dev` en la raíz): al abrir la app sin sesión entraba como administrador y escuchaba en toda la red. Nunca formó parte de la imagen de Docker. Para desarrollar se usan `backend/` y `frontend/`.
- Dependencias de JavaScript con avisos conocidos actualizadas (`minimatch`, `cross-spawn`, `parse5`), y una auditoría semanal en el CI.
- El límite de turnos por usuario no se aplicaba en el chat de la app, solo en `POST /chat` sin streaming. Ahora se aplica en los dos.
- Los límites de turnos por usuario y por API key se cuentan en la base de la app y valen igual con varias réplicas. Añade la migración `0010`.

### Corregido

- Cuando la API rechaza una pregunta, el chat muestra el motivo («Reintenta en 40 s.») en vez de «Error 429».
- Guardar comentarios o colores de una tabla desde el diagrama del chat daba error: la API no tenía esa ruta. Ahora existe `PATCH /api/v1/datasources/{id}/semantic/annotations`.
- Elegir un color de tabla en el editor del modelo impedía publicarlo. Las tablas aceptan ahora `color`, que solo se usa en los diagramas.

## [1.0.0] - 2026-12-22

Primera versión estable. Con el modelo recomendado (`gemma4:31b`) responde bien el 93 % de las 141 preguntas de la demo «Ventas» y el 91 a 92 % de las 90 del comercio omnicanal ([detalle](https://github.com/jmmana/AskYourData/blob/main/docs/PROVEEDORES_IA.md#modelo-recomendado)).

**Si usas la v0.1.0 con usuarios que no son administradores, actualiza:** podían cambiar los proveedores de IA desde la API. Antes de actualizar, respalda la base de la app y lee los cambios de nombre en «Cambiado»: variables de entorno, archivo de configuración, imagen y API keys. Ya no se publica imagen de Docker: se construye desde el repositorio.

### Añadido

- Conectar la base y usarla: `POST /api/v1/datasources` acepta solo `url` (el dialecto sale del motor de la URL y el nombre, de la base) y publica la versión 1 del modelo semántico leyendo el esquema (tablas, columnas, llaves, relaciones y un rol `lectura` que lee todo; sin métricas ni IA). La respuesta trae `model_ready` y `model_error`; `POST /api/v1/datasources/{id}/semantic/auto` reintenta, y el chat lo genera solo cuando pregunta un administrador. El historial marca esa versión con `auto_generated` (migración `0007`). Un modelo existente nunca se reemplaza. En la interfaz, «Nueva fuente» pide solo la URL de conexión (el resto va en «Opciones avanzadas») y lleva al chat con la fuente elegida.
- Guía de despliegue en producción `docs/DESPLIEGUE.md`: TLS, respaldo de la base de la app, rotación de llaves, usuario de solo lectura y réplica de lectura.
- Análisis del resultado: tarea `analysis` en la pasarela con comprobación de cifras y plantilla de respaldo (ADR 0010), que el orquestador emite y persiste con `analysis.delta` y `analysis`; el orden del turno pasa a respuesta, resultado (tabla y gráfico) y SQL al final.
- Demo omnicanal ampliada (ADR 0011): esquema SQLite de 18 tablas con semilla, modelo semántico con roles y métricas, evaluaciones grabadas (73 casos) y guía en `docs/DEMO_OMNICANAL.md`; elección de la demo por API y pantalla de primer uso para cargarla en el chat.
- Frontend: tarjeta de análisis, exportación a XLSX con carga diferida y neutralización de fórmulas, visor de código intercambiable y modal de SQL (también dentro del Shadow DOM del embed).
- El backend impone quién puede ver el SQL (`can_view_sql` por rol) y el rol `gerente_sucursal` filtra por sucursal las líneas, pagos y devoluciones.
- Eventos de streaming `analysis.delta` `{text}` y `analysis` `{text, source: llm | template}` en el contrato (`docs/FLUJO_CONVERSACIONAL.md`, `docs/API.md`) y en los SDKs de Python (`AnalysisDeltaEvent`, `AnalysisEvent`), TypeScript y .NET. Es un cambio aditivo: los clientes que ignoran tipos desconocidos no se rompen; los SDKs `0.1.0b1`/`0.1.0-beta.1` en .NET ya los omiten y en Python los entregan como `UnknownEvent` (#252, ADR 0010). El backend ya los emite.
- Imágenes de marca en `docs/assets/`: banner del flujo y diagrama de arquitectura (claro y oscuro) usados en `README.md` y `README.es.md`, icono del proyecto (512 y 1024 px), imagen de vista previa social (1280x640) y dos maquetas de la respuesta y del modal de SQL del chat (visión objetivo, aún no implementada; ver `docs/ROADMAP.md`).
- SDKs oficiales `askyourdata` (Python) y `@askyourdata/client` (TypeScript) en `sdks/`: modelos generados desde `docs/openapi/v1.json`, chat con aclaraciones, streaming SSE tipado y emisión de tokens de sesión del chat embebido.
- App anfitriona de ejemplo en `examples/integracion/` (login de prueba, `/askyourdata-token` y `<askyourdata-chat>`), con el perfil `integracion` de Compose y una prueba E2E de filtros por sucursal y de que la API key no llega al navegador.
- SDK de .NET (`AskYourData`, `net8.0`) en `sdks/dotnet/`, y publicación de los tres SDKs en beta con la misma versión y Trusted Publishing; las primeras betas son `askyourdata` `0.1.0b1` en PyPI y `@askyourdata/client` y `AskYourData` `0.1.0-beta.1` en npm y NuGet (`.github/workflows/publish-sdks.yml`, tags `sdk-v*`).

- Las métricas aceptan `joins`: la llave foránea por la que se llega a una tabla con varios caminos posibles (#326).
- La demo omnicanal se puede desglosar por los niveles superiores del catálogo (vista `catalogo`) y tiene la métrica «Valor vendido por producto» (#325). Quien ya la tenga cargada conserva su modelo y su base.

### Corregido

- Al corregir un SQL rechazado, la IA ya sabe qué día es: antes podía tomar otro año como «el año pasado» (#325).
- Un filtro sobre una tabla con dos caminos igual de cortos ya no elige uno en silencio: la pregunta se rechaza y explica qué falta en el modelo. En la demo omnicanal, «ventas en Medellín» usaba la ciudad del cliente y ahora usa la de la sucursal (#326).
- «Noviembre del año pasado», «primer trimestre del año pasado» y sus formas en inglés se entienden sin volver a preguntar el período (#325).
- El planificador rechaza lo que pide un dato que no está en el modelo, en vez de responder con otro parecido (#325).
- «Sales by channel» o «top 3 brands» ya no responden solo el total cuando el modelo semántico tiene los nombres en español (#325).
- El SQL que escribe la IA ya no puede sumar un valor repetido por una unión: «ventas por región del proveedor» contaba cada factura una vez por línea (#325).
- Una consulta que cruza tablas sin una condición que las relacione se rechaza: multiplicaba las filas y daba una cifra falsa (#325).

### Seguridad

- Cerrar sesión anula los tokens ya emitidos en ese dispositivo; antes solo borraba la cookie y el token de refresco seguía sirviendo hasta 7 días (#329). Las sesiones en otros dispositivos no se cierran. Añade la migración `0009`.
- El bloqueo por intentos fallidos de inicio de sesión se guarda en la base de la app y vale igual con varias réplicas; antes cada proceso contaba por separado (#329). Añade la migración `0008`.
- Crear, editar, eliminar y enrutar proveedores de IA exige administrador también en la API; antes solo lo impedía la interfaz. Afecta a la v0.1.0: quien la use con usuarios no administradores debe actualizar.
- Listar proveedores ya no muestra a los usuarios normales la configuración, los parámetros ni el final enmascarado de las claves (#329).
- Todas las respuestas llevan cabeceras de seguridad: la interfaz ya no se puede mostrar dentro de un iframe de otra página. El chat embebido no cambia, porque es un componente web.

### Cambiado

- La imagen de Docker ya no se publica en GHCR: `docker compose up --build` la construye desde el repositorio. El chart de Helm usa por defecto `askyourdata:1.0.0`; indica en `image.repository` el registro donde subas la tuya.
- Los gráficos de la app completa (barras, apiladas, líneas, área y torta) los dibuja WarUI 2.0.0; el chat embebido sigue con recharts por su límite de tamaño (#260).
- Los detalles de los pasos del razonamiento hablan en lenguaje de negocio: «Entender» describe la intención («Pregunta por una cifra», «Falta un dato para responder») en vez de su código; «Construir» y «Comparar» dicen qué datos se usan («Usa el resumen diario: el mensual no incluye el mes en curso», «Consulta las tablas de origen») sin nombres de tablas ni números de regla; «Validar» dice «Consulta revisada: solo lee datos permitidos», y el reintento del plan y la reparación del SQL libre ya no muestran el mensaje interno. El motivo técnico del enrutamiento sigue en la vista previa del editor del modelo y pasa al log del turno; el SQL, la tabla resumida elegida, `QUERY_RUN` y el contrato de eventos no cambian.
- sqlguardllm pasa de `>=0.3.0a1,<0.4` a la versión estable **1.1.x** (`>=1.1,<2`, lockfile actualizado; sin cambios de API en `Guard`, `Policy`, `check` ni en los códigos de violación). Se añaden pruebas de ataque permanentes (`backend/tests/engine/test_guard_attacks.py`) y `docs/SEGURIDAD.md` indica la versión y las garantías (#236).
- Documentación: `README.md` pasa a ser el principal, en inglés y con la estructura del estándar de repositorios de jmmana (por qué existe, inicio rápido ejecutado de punta a punta, qué obtienes con su estado, qué garantiza, cómo funciona, SDKs, estado del proyecto), y `README.es.md` es su versión en español; se elimina `README.en.md`. `.github/showcase.toml` declara los tres registros, para las tarjetas de descargas.
- `docs/RELEASING-SDKS.md` reescrito con la configuración real de PyPI, npm y NuGet, la regla de versiones, cómo verificar cada registro y una tabla de problemas conocidos. Los README de los tres SDKs ahora son guías completas (instalación, inicio rápido, streaming, errores, autenticación con keys `ayd_` y compatibilidad); el índice `docs/README.md` actualizado y estados «diseño» obsoletos corregidos en la documentación.
- `askyourdata keys create|list|revoke` dentro del contenedor se invoca con `docker compose exec askyourdata docker-entrypoint.sh askyourdata keys …` (el entrypoint carga la llave de cifrado de `/data/secret.key`); la documentación y el ejemplo de integración ya lo dicen así.
- El proyecto se llama ahora **AskYourData** (antes ChatWithData, y antes ChatIApp) y vive en [jmmana/AskYourData](https://github.com/jmmana/AskYourData). Al ser un proyecto sin publicar, solo se leen los nombres nuevos. Si venías de una versión anterior:
  - Variables de entorno: `CHATWITHDATA_*` (y `CHATIAPP_*` de la v0.1.0) pasan a `ASKYOURDATA_*` (por ejemplo `ASKYOURDATA_SECRET_KEY`).
  - Archivo de configuración: `chatwithdata.yaml` pasa a `askyourdata.yaml`.
  - Imagen: se llama `askyourdata`; el chart de Helm está en `deploy/helm/askyourdata`.
  - API keys: las nuevas empiezan por `ayd_`. Las `cwd_` ya emitidas se siguen verificando; las `chia_` de la v0.1.0 dejan de valer y hay que crearlas de nuevo.
  - Chat embebido: `<chatwithdata-chat>` pasa a `<askyourdata-chat>`, el script a `/embed/v1/askyourdata.js` y las variables CSS a `--askyourdata-*`.
  - SDKs: `chatwithdata` (PyPI) pasa a `askyourdata` y `@chatwithdata/client` (npm) a `@askyourdata/client`.
  - Métricas Prometheus: los prefijos `chatiapp_` y `chatwithdata_` pasan a `askyourdata_`.

### Limitaciones conocidas

- Ante una métrica o un lugar ambiguo suele responder en vez de preguntar, y algunas preguntas sobre la jerarquía de empleados dan un resultado equivocado (#325).
- El límite de turnos por minuto del chat se cuenta por proceso: con varias réplicas, cada una cuenta por separado.
- La revisión de seguridad previa fue interna; no hubo auditoría externa ni prueba de penetración (#329).
- Los SDKs siguen en beta.

## [0.1.0] - 2026-11-27

Primera versión usable: pregunta a tu base de datos en lenguaje natural y recibe una respuesta con su razonamiento a la vista.

### Añadido

- Chat con respuesta en streaming y razonamiento visible; el agente pide el período cuando la pregunta lo necesita, reintenta el plan con el error de verificación y no añade dimensiones que la pregunta no pide.
- Modelo semántico en YAML (métricas, tablas resumidas, relaciones, roles con tablas ocultas y filtros por fila) y pantallas para editarlo, importar la estructura de la base, probar métricas y pedir sugerencias a la IA.
- Guardián de SQL ([sqlguardllm](https://github.com/jmmana/sqlguardllm)): solo `SELECT` permitido por el modelo semántico y el rol del usuario.
- Hub de proveedores de IA con enrutamiento por tarea y respaldo entre proveedores; Ollama local incluido.
- Niveles de privacidad hacia el modelo (`schema`, `aggregates`, `samples`) y defensa contra inyección de prompt directa e indirecta, con pruebas.
- Usuarios y roles, «Ver como», claves de API, auditoría y métricas Prometheus.
- Integración en otras apps: `POST /api/v1/chat` sin streaming, chat embebible (`<askyourdata-chat>` y paquete React) con sesiones de corta duración, contrato `/api/v1` versionado con OpenAPI publicado en `docs/openapi/v1.json` y control de cambios incompatibles en CI.
- Pantalla de evaluación para comparar proveedores y runner de evaluación con planes grabados que corre en CI y exige 100 %.
- Demo «Ventas (demo)» creada al arrancar; imagen única con SQLite y perfiles de Compose para PostgreSQL y Ollama; chart de Helm para Kubernetes probado en `kind`.
- Accesibilidad AA, tema oscuro y diseño responsive, con pruebas E2E en CI.

### Cambiado

- GitHub Models se retira del catálogo de proveedores: GitHub lo cerró el 30 de julio de 2026. La suscripción de Copilot (`github_copilot/`) tampoco se ofrece; el análisis está en `docs/spikes/github-copilot.md`.

### Limitaciones conocidas

- Con modelos pequeños (7B) el planificador puede equivocarse; hay un reintento con el error de verificación, pero conviene un modelo mayor para uso real.
- La verificación manual con un proveedor de pago (10 preguntas de la demo) está pendiente.
- Los SDKs de Python y TypeScript generados desde OpenAPI y la app anfitriona de ejemplo están en desarrollo y no forman parte de esta versión.
