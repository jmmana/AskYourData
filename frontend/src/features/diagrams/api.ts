import { apiRequest } from "@/lib/api";
import { readStoredLayout, resolveDiagramStorageKey, writeStoredLayout } from "@/lib/diagramLayout";
import type { StoredDiagramLayout } from "@/lib/diagramLayout";

export type TargetKind = "table" | "column" | "relationship";

/** Elemento del modelo: `tabla`, `tabla.columna` u `origen.col->destino.col`. */
export interface Target {
  target_kind: TargetKind;
  target_ref: string;
}

export interface Note extends Target {
  id: string;
  text: string;
}

export interface Comment extends Target {
  id: string;
  text: string;
  resolved: boolean;
  /** Correo de quien lo escribió; `null` si su usuario ya no existe. */
  author: string | null;
  created_at: string;
}

export interface Thread extends Comment {
  replies: Comment[];
}

export interface SavedDiagram {
  id: string;
  name: string;
  layout: {
    positions: NonNullable<StoredDiagramLayout["positions"]>;
    view: Omit<StoredDiagramLayout, "positions">;
  };
  updated_at: string;
}

const base = (datasourceId: string) => `/datasources/${datasourceId}`;

export const listNotes = (ds: string) => apiRequest<Note[]>(`${base(ds)}/notes`);
export const createNote = (ds: string, target: Target, text: string) =>
  apiRequest<Note>(`${base(ds)}/notes`, { method: "POST", body: { ...target, text } });
export const updateNote = (ds: string, id: string, text: string) =>
  apiRequest<Note>(`${base(ds)}/notes/${id}`, { method: "PATCH", body: { text } });
export const deleteNote = (ds: string, id: string) =>
  apiRequest<void>(`${base(ds)}/notes/${id}`, { method: "DELETE" });

export const listComments = (ds: string) => apiRequest<Thread[]>(`${base(ds)}/comments`);
export const createComment = (ds: string, target: Target, text: string) =>
  apiRequest<Thread>(`${base(ds)}/comments`, { method: "POST", body: { ...target, text } });
export const replyComment = (ds: string, id: string, text: string) =>
  apiRequest<Thread>(`${base(ds)}/comments/${id}/replies`, { method: "POST", body: { text } });
export const setResolved = (ds: string, id: string, resolved: boolean) =>
  apiRequest<Thread>(`${base(ds)}/comments/${id}/${resolved ? "resolve" : "reopen"}`, {
    method: "POST",
  });

export const listDiagrams = (ds: string) => apiRequest<SavedDiagram[]>(`${base(ds)}/diagrams`);
export const deleteDiagram = (ds: string, id: string) =>
  apiRequest<void>(`${base(ds)}/diagrams/${id}`, { method: "DELETE" });

/** Lo que se ve ahora: el diagrama guarda cada cambio de disposición en el navegador. */
function currentLayout(ds: string): SavedDiagram["layout"] {
  const { positions = {}, ...view } = readStoredLayout(resolveDiagramStorageKey(ds, [])) ?? {};
  return { positions, view };
}

export const createDiagram = (ds: string, name: string, tables: string[]) =>
  apiRequest<SavedDiagram>(`${base(ds)}/diagrams`, {
    method: "POST",
    body: { name, tables, layout: currentLayout(ds) },
  });
export const updateDiagram = (ds: string, id: string, tables: string[]) =>
  apiRequest<SavedDiagram>(`${base(ds)}/diagrams/${id}`, {
    method: "PATCH",
    body: { tables, layout: currentLayout(ds) },
  });

/** Pone la disposición guardada como la actual; el diagrama la lee al volver a montarse. */
export function applyDiagram(ds: string, { layout }: SavedDiagram): void {
  writeStoredLayout(resolveDiagramStorageKey(ds, []), {
    ...layout.view,
    positions: layout.positions,
  });
}
