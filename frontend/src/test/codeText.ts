/**
 * Texto del código que muestra `CodeViewer`: el `<code>` básico o, con WarUI, el contenido del
 * Shadow DOM de `<war-code-view>` (las consultas de testing-library no lo atraviesan; WarUI#3570).
 */
export function codeText(root: ParentNode): string | undefined {
  const host = root.querySelector("war-code-view");
  if (host?.shadowRoot) return host.shadowRoot.textContent ?? undefined;
  return root.querySelector("code")?.textContent ?? undefined;
}
