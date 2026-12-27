import { useQuery } from "@tanstack/react-query";

import { api } from "../api/client";
import { formatUsd } from "../lib/format";
import { modeCopy } from "../lib/mode";
import { Database, Moon, Sun } from "./icons";
import { Button, Chip } from "./ui";

export function Header({ theme, onToggleTheme, onOpenSchema }: {
  theme: "light" | "dark"; onToggleTheme: () => void; onOpenSchema: () => void;
}) {
  // Fetched on page load: besides the mode, this starts a serverless instance
  // while the visitor is still reading, so the first question is not the one
  // that waits for it.
  const health = useQuery({ queryKey: ["health"], queryFn: api.health, refetchInterval: 30_000 });
  return (
    <header className="sticky top-0 z-20 border-b border-line bg-surface/95 backdrop-blur">
      <div className="mx-auto flex max-w-[1600px] items-center gap-3 px-4 py-2.5">
        <svg
          width="28"
          height="28"
          viewBox="0 0 64 64"
          fill="none"
          xmlns="http://www.w3.org/2000/svg"
          className="shrink-0"
          aria-hidden="true"
        >
          <rect width="64" height="64" rx="14" fill="#090D16" />
          <ellipse cx="30" cy="18" rx="16" ry="6" fill="#10B981" fillOpacity="0.22" stroke="#34D399" strokeWidth="3" />
          <path d="M14 18V31C14 34.3 21.2 37 30 37C33 37 35.8 36.7 38.2 36.1" stroke="#34D399" strokeWidth="3" strokeLinecap="round" />
          <path d="M14 31V44C14 47.3 21.2 50 30 50C32.4 50 34.6 49.8 36.6 49.4" stroke="#34D399" strokeWidth="3" strokeLinecap="round" />
          <path d="M46 18V29" stroke="#34D399" strokeWidth="3" strokeLinecap="round" />
          <circle cx="46" cy="43" r="10" fill="#090D16" stroke="#2DD4BF" strokeWidth="3" />
          <path d="M41.5 43L44.6 46.1L50.8 39.9" stroke="#2DD4BF" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
        <div className="min-w-0 shrink-0">
          <h1 className="text-[15px] font-semibold leading-tight text-ink">VeriSQL</h1>
          <p className="hidden truncate text-[11.5px] text-ink-3 sm:block">Text-to-SQL behind a read-only database role, with every check shown</p>
        </div>
        <div className="ml-auto flex items-center gap-2">
          {health.data?.mode_reason && (
            <span data-testid="mode-badge" data-reason={health.data.mode_reason} title={modeCopy(health.data.mode_reason, health.data.resets_in_s).detail}>
              <Chip tone="info">
                <span className="sm:hidden">Demo · $0</span>
                <span className="hidden sm:inline">{modeCopy(health.data.mode_reason, health.data.resets_in_s).label}</span>
              </Chip>
            </span>
          )}
          {health.data?.mode === "live" && (
            <span className="hidden font-mono text-[11px] text-ink-3 md:inline" data-testid="live-budget">
              {formatUsd(health.data.budget.spent_today_usd)} of {formatUsd(health.data.budget.daily_ceiling_usd)} today
            </span>
          )}
          {health.isError && <Chip tone="fail">API offline</Chip>}
          <Button variant="secondary" onClick={onOpenSchema}><Database size={14} /> <span className="hidden sm:inline">Schema</span></Button>
          <Button variant="ghost" onClick={onToggleTheme} aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}>
            {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
          </Button>
        </div>
      </div>
    </header>
  );
}