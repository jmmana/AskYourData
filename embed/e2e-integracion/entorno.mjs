import { tmpdir } from "node:os";
import { join } from "node:path";

export const ASKYOURDATA = "http://localhost:4111";
export const HOST = "http://localhost:4112";
/** Carpeta desechable con la base, la demo y la API key de la corrida. */
export const FOLDER = join(tmpdir(), "askyourdata-e2e-integracion");
