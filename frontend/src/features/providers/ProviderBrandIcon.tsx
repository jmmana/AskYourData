import { Bot, Cloud, Cpu, Globe, Sparkles, Terminal } from "lucide-react";

interface ProviderBrandIconProps {
  kind: string;
  className?: string;
}

const KIND_STYLE: Record<string, { bg: string; fg: string; abbr: string }> = {
  anthropic: {
    bg: "bg-amber-50 border-amber-200/80 dark:bg-amber-950/40 dark:border-amber-800/60",
    fg: "text-amber-700 dark:text-amber-300",
    abbr: "A\\",
  },
  openai: {
    bg: "bg-emerald-50 border-emerald-200/80 dark:bg-emerald-950/40 dark:border-emerald-800/60",
    fg: "text-emerald-700 dark:text-emerald-300",
    abbr: "OA",
  },
  gemini: {
    bg: "bg-indigo-50 border-indigo-200/80 dark:bg-indigo-950/40 dark:border-indigo-800/60",
    fg: "text-indigo-600 dark:text-indigo-300",
    abbr: "G",
  },
  vertex_ai: {
    bg: "bg-sky-50 border-sky-200/80 dark:bg-sky-950/40 dark:border-sky-800/60",
    fg: "text-sky-700 dark:text-sky-300",
    abbr: "VX",
  },
  bedrock: {
    bg: "bg-orange-50 border-orange-200/80 dark:bg-orange-950/40 dark:border-orange-800/60",
    fg: "text-orange-700 dark:text-orange-300",
    abbr: "AWS",
  },
  azure_openai: {
    bg: "bg-blue-50 border-blue-200/80 dark:bg-blue-950/40 dark:border-blue-800/60",
    fg: "text-blue-700 dark:text-blue-300",
    abbr: "AZ",
  },
  azure_ai: {
    bg: "bg-blue-50 border-blue-200/80 dark:bg-blue-950/40 dark:border-blue-800/60",
    fg: "text-blue-700 dark:text-blue-300",
    abbr: "AF",
  },
  deepseek: {
    bg: "bg-cyan-50 border-cyan-200/80 dark:bg-cyan-950/40 dark:border-cyan-800/60",
    fg: "text-cyan-700 dark:text-cyan-300",
    abbr: "DS",
  },
  groq: {
    bg: "bg-rose-50 border-rose-200/80 dark:bg-rose-950/40 dark:border-rose-800/60",
    fg: "text-rose-700 dark:text-rose-300",
    abbr: "GQ",
  },
  mistral: {
    bg: "bg-orange-50 border-orange-200/80 dark:bg-orange-950/40 dark:border-orange-800/60",
    fg: "text-orange-700 dark:text-orange-300",
    abbr: "M",
  },
  fake: {
    bg: "bg-slate-100 border-slate-200 dark:bg-slate-800 dark:border-slate-700",
    fg: "text-slate-700 dark:text-slate-200",
    abbr: "DM",
  },
};

export function ProviderBrandIcon({ kind, className = "size-8" }: ProviderBrandIconProps) {
  const style = KIND_STYLE[kind];
  if (kind === "gemini") {
    return (
      <span
        aria-hidden
        className={`inline-flex shrink-0 items-center justify-center rounded-lg border ${style.bg} ${style.fg} ${className}`}
      >
        <Sparkles className="size-4" />
      </span>
    );
  }
  if (kind === "ollama" || kind === "vllm" || kind === "lm_studio" || kind === "openai_compatible") {
    return (
      <span
        aria-hidden
        className={`inline-flex shrink-0 items-center justify-center rounded-lg border border-slate-200 bg-slate-100 text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 ${className}`}
      >
        <Terminal className="size-4" />
      </span>
    );
  }
  if (style) {
    return (
      <span
        aria-hidden
        className={`inline-flex shrink-0 items-center justify-center rounded-lg border font-mono text-[11px] font-bold tracking-tight ${style.bg} ${style.fg} ${className}`}
      >
        {style.abbr}
      </span>
    );
  }
  if (kind === "openrouter") {
    return (
      <span
        aria-hidden
        className={`inline-flex shrink-0 items-center justify-center rounded-lg border border-indigo-200 bg-indigo-50 text-indigo-600 dark:border-indigo-800 dark:bg-indigo-950/50 dark:text-indigo-300 ${className}`}
      >
        <Globe className="size-4" />
      </span>
    );
  }
  if (kind.startsWith("qwen") || kind === "kimi" || kind === "glm" || kind === "minimax" || kind === "doubao") {
    return (
      <span
        aria-hidden
        className={`inline-flex shrink-0 items-center justify-center rounded-lg border border-cyan-200 bg-cyan-50 text-cyan-700 dark:border-cyan-800 dark:bg-cyan-950/50 dark:text-cyan-300 ${className}`}
      >
        <Cpu className="size-4" />
      </span>
    );
  }
  return (
    <span
      aria-hidden
      className={`inline-flex shrink-0 items-center justify-center rounded-lg border border-border bg-muted text-muted-foreground ${className}`}
    >
      {kind === "xai" ? <Cloud className="size-4" /> : <Bot className="size-4" />}
    </span>
  );
}
