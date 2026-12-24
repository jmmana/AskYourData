/** Isotipo de AskYourData y logos de los proveedores de entrada. */
export function AskYourDataMark() {
  return (
    <svg
      viewBox="0 0 56 52"
      className="h-10 w-11 shrink-0"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="ayd-card-blue" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#6366F1" />
          <stop offset="100%" stopColor="#2563EB" />
        </linearGradient>
        <linearGradient id="ayd-card-cyan" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#3B82F6" />
          <stop offset="100%" stopColor="#06B6D4" />
        </linearGradient>
      </defs>
      {/* Burbuja frontal derecha / inferior */}
      <path
        d="M22 21 h22 a5 5 0 0 1 5 5 v13 a5 5 0 0 1 -5 5 h-6 l-4 4.5 v-4.5 h-12 a5 5 0 0 1 -5 -5 v-13 a5 5 0 0 1 5 -5z"
        fill="url(#ayd-card-cyan)"
        opacity="0.92"
      />
      {/* Burbuja principal izquierda con cilindro de base de datos */}
      <path
        d="M8 10 h21 a5 5 0 0 1 5 5 v17 a5 5 0 0 1 -5 5 h-11 l-5.5 5 v-5 h-4.5 a5 5 0 0 1 -5 -5 v-17 a5 5 0 0 1 5 -5z"
        fill="url(#ayd-card-blue)"
      />
      {/* Cilindro de base de datos */}
      <ellipse cx="18.5" cy="17.5" rx="7" ry="2.5" fill="#FFFFFF" />
      <path
        d="M11.5 21.2 c0 1.4 3.1 2.5 7 2.5 s7 -1.1 7 -2.5 v3.3 c0 1.4 -3.1 2.5 -7 2.5 s-7 -1.1 -7 -2.5z"
        fill="#FFFFFF"
        opacity="0.95"
      />
      <path
        d="M11.5 26.8 c0 1.4 3.1 2.5 7 2.5 s7 -1.1 7 -2.5 v3 c0 1.4 -3.1 2.5 -7 2.5 s-7 -1.1 -7 -2.5z"
        fill="#FFFFFF"
        opacity="0.9"
      />
      {/* Líneas de circuito con nodos tecnológicos */}
      <path
        d="M34 15 h6.5 l3 -3 M34 20 h10 M34 25 h7 l3 3"
        fill="none"
        stroke="#2563EB"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="44.5" cy="11.5" r="2" fill="#3B82F6" />
      <circle cx="45.5" cy="20" r="2" fill="#06B6D4" />
      <circle cx="45" cy="28.5" r="2" fill="#6366F1" />
    </svg>
  );
}

export function GoogleIcon() {
  return (
    <svg viewBox="0 0 24 24" className="size-4 shrink-0" aria-hidden="true">
      <path
        fill="#4285F4"
        d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"
      />
      <path
        fill="#34A853"
        d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"
      />
      <path
        fill="#FBBC05"
        d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z"
      />
      <path
        fill="#EA4335"
        d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z"
      />
    </svg>
  );
}

export function MicrosoftIcon() {
  return (
    <svg viewBox="0 0 24 24" className="size-4 shrink-0" aria-hidden="true">
      <rect x="2" y="2" width="9.2" height="9.2" fill="#F25022" />
      <rect x="12.8" y="2" width="9.2" height="9.2" fill="#7FBA00" />
      <rect x="2" y="12.8" width="9.2" height="9.2" fill="#00A4EF" />
      <rect x="12.8" y="12.8" width="9.2" height="9.2" fill="#FFB900" />
    </svg>
  );
}
