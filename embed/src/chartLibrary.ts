// El embed no incluye WarUI: `vite.shared.ts` y `tsconfig.app.json` apuntan aquí en lugar de a
// `frontend/src/features/chat/results/chartLibrary.ts`, y los gráficos siguen con recharts.
export { RechartsChart as chartLibrary } from "@/features/chat/results/RechartsChart";
