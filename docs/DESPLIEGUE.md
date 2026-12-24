# Despliegue en producción

Lista de lo que debes resolver antes de exponer AskYourData a usuarios reales. Para el arranque rápido ve el [README](../README.md); para Kubernetes, [INTEGRACION.md](INTEGRACION.md#kubernetes-con-helm); para el modelo de amenazas, [SEGURIDAD.md](SEGURIDAD.md).

## 1. TLS

AskYourData escucha en HTTP (`8080`) y no termina TLS. Publícalo siempre detrás de un proxy inverso o balanceador que lo haga (Caddy, Nginx, Traefik, un Ingress, un balanceador de la nube):

- Redirige HTTP a HTTPS y envía `X-Forwarded-Proto`/`X-Forwarded-For`.
- Agrega `Strict-Transport-Security` en el proxy, que es quien termina TLS. La app ya envía el resto de cabeceras de seguridad (`frame-ancestors`, `X-Frame-Options`, `X-Content-Type-Options`, `Referrer-Policy`).
- Define `ASKYOURDATA_PUBLIC_URL` con la URL `https://…` pública.
- No expongas el puerto `8080` directamente a Internet.
- En Helm, activa el Ingress y rellena `ingress.tls` en `values.yaml` con el Secret del certificado.
- Si incrustas el chat en otra app, esa app también debe servirse por HTTPS.

### Correo

Opcional. Con un servidor SMTP, las personas pueden [recuperar su contraseña](SEGURIDAD.md#recuperar-la-contraseña) por su cuenta y [recibir sus tableros](SEGURIDAD.md#informes-por-correo). Define estas variables, todas con el prefijo `ASKYOURDATA_`, junto con `ASKYOURDATA_PUBLIC_URL`, y reinicia. Si falta alguna, la app no arranca y dice cuál.

| Variable | Valor |
|---|---|
| `SMTP_HOST` | Servidor de correo. Sin ella no se envía nada |
| `SMTP_PORT` | `587` por defecto |
| `SMTP_SECURITY` | `starttls` (por defecto), `tls` (normalmente en el puerto 465) o `none`, solo para un servidor de tu propia red y sin contraseña |
| `SMTP_USERNAME`, `SMTP_PASSWORD` | Si el servidor las pide. En Gmail, una contraseña de aplicación |
| `MAIL_FROM` | Remitente: `AskYourData <avisos@tu-empresa.com>` |

## Entrar con Google o Microsoft

Opcional. Registra AskYourData como aplicación web en el proveedor, con esta dirección de retorno: `https://<tu-dominio>/api/v1/auth/oidc/<id>/callback`. Después define estas variables junto con `ASKYOURDATA_PUBLIC_URL` y reinicia. Si falta alguna, la app no arranca y dice cuál.

| Proveedor | `<id>` | Variables `ASKYOURDATA_…` |
|---|---|---|
| Google | `google` | `OIDC_GOOGLE_CLIENT_ID`, `OIDC_GOOGLE_CLIENT_SECRET` |
| Microsoft Entra ID | `microsoft` | `OIDC_MICROSOFT_TENANT_ID` (el identificador de tu organización), `OIDC_MICROSOFT_CLIENT_ID`, `OIDC_MICROSOFT_CLIENT_SECRET` |
| Otro (Okta, Keycloak, Auth0…) | `oidc` | `OIDC_ISSUER`, `OIDC_CLIENT_ID`, `OIDC_CLIENT_SECRET` y, para el texto del botón, `OIDC_NAME` |

Da de alta antes a cada persona en **Usuarios**, con el mismo correo de Google o el nombre de inicio de sesión de Microsoft ([reglas](SEGURIDAD.md#entrar-con-google-o-microsoft)).

## 2. Respaldo de la base de la app

La base de la app guarda configuración, modelos semánticos versionados, conversaciones, auditoría y credenciales cifradas (ver [ARQUITECTURA.md](ARQUITECTURA.md)).

- **SQLite (volumen `/data`)**: haz copias con la API de respaldo en línea de SQLite (`sqlite3 /data/<archivo>.db ".backup '/respaldo/app.db'"`), no copiando el archivo en caliente: la base usa modo WAL. Programa la copia (cron o `CronJob`) y guárdala fuera del volumen.
- **PostgreSQL** (`ASKYOURDATA_DATABASE_URL`): usa `pg_dump` o los respaldos continuos de tu proveedor.
- Respalda **también la llave** `ASKYOURDATA_SECRET_KEY`, por separado y en un gestor de secretos: sin ella las credenciales cifradas del respaldo no se pueden leer. Si no la defines, se genera en `/data/secret.key`; en producción defínela tú.
- Prueba la restauración en un entorno aparte antes de necesitarla.
- Con SQLite se admite una sola réplica; para más réplicas usa PostgreSQL.

## 3. Rotación de llaves

- **Llave de cifrado y de firma** (`ASKYOURDATA_SECRET_KEY`): cifra las credenciales guardadas (Fernet) y firma los JWT. Para rotarla, pon la nueva en `ASKYOURDATA_SECRET_KEY` y la anterior en `ASKYOURDATA_SECRET_KEY_PREVIOUS`; las credenciales se descifran con ambas (MultiFernet) y se recifran con la nueva con `python -m app.security.rotate`. Cuando termine, retira la anterior. Los JWT vigentes (15 minutos) dejan de valer al cambiar la llave.
- **API keys del servidor** (`ayd_…`): se crean, listan y revocan con `docker compose exec askyourdata docker-entrypoint.sh askyourdata keys create|list|revoke`. Rótalas creando la nueva, cambiando la app cliente y revocando la anterior.
- **Llaves de los proveedores de IA y contraseñas de las bases**: cámbialas en el proveedor y actualízalas en la pantalla correspondiente; no se guardan en `values.yaml` ni en el repositorio.
- Define una periodicidad (por ejemplo, cada 90 días y tras cualquier sospecha de filtración).

## 4. Usuario de solo lectura

El guardián de SQL no es la única defensa: el usuario con el que AskYourData se conecta a tus datos no debe poder escribir. Crea uno con `SELECT` solo sobre las tablas o vistas del modelo y con transacciones de solo lectura y tiempo máximo. Los ejemplos para PostgreSQL, MySQL/MariaDB y SQL Server están en [BASES_DE_DATOS.md](BASES_DE_DATOS.md#usuario-de-solo-lectura).

## 5. Réplica de lectura

Conecta AskYourData a una **réplica de lectura** de la base operativa cuando exista: las consultas analíticas no compiten con la operación y un error de configuración no toca el primario. Aplica el usuario de solo lectura también en la réplica y vigila el retraso de replicación si tus preguntas exigen datos recientes.

## 6. Lista de verificación previa

- [ ] TLS en el proxy y `ASKYOURDATA_PUBLIC_URL` en `https`.
- [ ] `ASKYOURDATA_SECRET_KEY` definida, estable entre reinicios y respaldada aparte.
- [ ] Respaldo programado de la base de la app y restauración probada.
- [ ] Usuario de solo lectura (y réplica si existe) para cada fuente de datos.
- [ ] Contraseña del administrador inicial cambiada y API keys con los alcances mínimos.
- [ ] Métricas y trazas conectadas ([OBSERVABILIDAD.md](OBSERVABILIDAD.md)).
- [ ] Nivel de privacidad hacia el modelo revisado (`schema`, `aggregates`, `samples`).
