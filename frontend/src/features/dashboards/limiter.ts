/** Ejecuta como máximo `max` tareas a la vez; las demás esperan su turno en orden. */
export function createLimiter(max: number) {
  const waiting: (() => void)[] = [];
  let running = 0;
  return async function limited<T>(task: () => Promise<T>): Promise<T> {
    // Quien termina cede su lugar al siguiente: `running` no baja mientras haya alguien en cola.
    if (running >= max) await new Promise<void>((resolve) => waiting.push(resolve));
    else running += 1;
    try {
      return await task();
    } finally {
      const next = waiting.shift();
      if (next) next();
      else running -= 1;
    }
  };
}
