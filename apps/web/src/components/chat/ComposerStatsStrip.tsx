import { useEffect, useRef, useState } from "react";
import { DatabaseIcon, GaugeIcon } from "lucide-react";

import type {
  OrchestrationV2ProviderTurn,
  OrchestrationV2ProviderTurnTokenUsage,
} from "@t3tools/contracts";

import {
  compactDuration,
  compactTokens,
  computeTurnTokenStats,
  hasNoTurnUsage,
  turnTokenTotal,
  type TurnTokenStats,
} from "../../lib/turnTokenStats";
import { cn } from "../../lib/utils";

/** Minimal shape of a projection turn item needed for the session aggregates. */
export interface ComposerStatsItem {
  readonly type: string;
  readonly status: string;
  readonly providerTurnId?: unknown;
  readonly startedAt?: unknown;
  readonly completedAt?: unknown;
}

type WireTime = string | { readonly epochMilliseconds: number } | null | undefined;

function epochMillis(value: WireTime): number {
  if (value === null || value === undefined) return Number.NaN;
  if (typeof value === "string") return Date.parse(value);
  if (typeof value === "object" && "epochMilliseconds" in value) {
    return value.epochMilliseconds;
  }
  return Number.NaN;
}

function group(value: number): string {
  return Math.round(value).toLocaleString("en-US");
}

const LLM_ITEM_TYPES = new Set(["assistant_message", "reasoning"]);
const TOOL_ITEM_TYPES = new Set([
  "command_execution",
  "dynamic_tool",
  "file_change",
  "file_search",
  "proposed_plan",
  "subagent",
  "todo_list",
  "web_search",
]);
const NON_STEP_ITEM_TYPES = new Set([
  "checkpoint",
  "compaction",
  "error",
  "handoff",
  "notification",
  "run_interrupt_request",
  "run_interrupt_result",
  "system_notice",
  "thread_created",
  "user_message",
]);

interface SessionStats {
  readonly turns: number;
  readonly steps: number;
  readonly llmMs: number;
  readonly toolMs: number;
  readonly avgTtftMs: number | null;
  readonly tps: number | null;
}

interface TokenStats {
  readonly totalTokens: number;
  readonly inputTokens: number;
  readonly cachedInputTokens: number;
  readonly uncachedInputTokens: number;
  readonly outputTokens: number;
  readonly cacheHitPercent: number | null;
}

function durationMsOf(item: ComposerStatsItem): number | null {
  const startedAt = epochMillis(item.startedAt as WireTime);
  const completedAt = epochMillis(item.completedAt as WireTime);
  return Number.isFinite(startedAt) && Number.isFinite(completedAt) && completedAt > startedAt
    ? completedAt - startedAt
    : null;
}

function aggregateSessionStats(
  turns: ReadonlyArray<OrchestrationV2ProviderTurn>,
  items: ReadonlyArray<ComposerStatsItem>,
  tokenStats: TokenStats,
  latestTurnTps: number | null,
): SessionStats {
  let steps = 0;
  let userTurns = 0;
  let itemLlmMs = 0;
  let toolMs = 0;
  let waitMs = 0;

  for (const item of items) {
    if (item.type === "user_message") userTurns += 1;
    if (!NON_STEP_ITEM_TYPES.has(item.type)) steps += 1;

    if (LLM_ITEM_TYPES.has(item.type)) {
      const durationMs = durationMsOf(item);
      if (durationMs !== null) itemLlmMs += durationMs;
    } else if (TOOL_ITEM_TYPES.has(item.type)) {
      const durationMs = durationMsOf(item);
      if (durationMs !== null) toolMs += durationMs;
    } else if (item.type === "user_input_request") {
      const durationMs = durationMsOf(item);
      if (durationMs !== null) waitMs += durationMs;
    }
  }

  // Assistant/reasoning item durations are unreliable (some providers stamp
  // startedAt at completion), so LLM time is derived as turn wall-clock minus
  // measured tool execution and time spent waiting on the user. The item sum
  // is only a fallback when no turn has completed yet.
  let wallMs = 0;
  const ttftSamples: number[] = [];
  const itemsByTurn = new Map<string, ComposerStatsItem[]>();
  for (const item of items) {
    if (item.providerTurnId === null || item.providerTurnId === undefined) continue;
    const key = String(item.providerTurnId);
    const list = itemsByTurn.get(key);
    if (list === undefined) itemsByTurn.set(key, [item]);
    else list.push(item);
  }
  for (const turn of turns) {
    const startedAt = epochMillis(turn.startedAt as WireTime);
    const completedAt = epochMillis(turn.completedAt as WireTime);
    if (Number.isFinite(startedAt) && Number.isFinite(completedAt) && completedAt > startedAt) {
      wallMs += completedAt - startedAt;
    }
    if (!Number.isFinite(startedAt)) continue;
    // Per-step TTFT: gap from the previous item's completion (or turn start)
    // to the next reasoning/tool item's start — the first token of that step.
    const turnItems = (itemsByTurn.get(String(turn.id)) ?? []).toSorted((a, b) => {
      const aStart = epochMillis(a.startedAt as WireTime);
      const bStart = epochMillis(b.startedAt as WireTime);
      return (Number.isFinite(aStart) ? aStart : 0) - (Number.isFinite(bStart) ? bStart : 0);
    });
    let prevEnd = startedAt;
    for (const item of turnItems) {
      const itemStart = epochMillis(item.startedAt as WireTime);
      if (
        Number.isFinite(itemStart) &&
        (item.type === "reasoning" || TOOL_ITEM_TYPES.has(item.type))
      ) {
        const gap = itemStart - prevEnd;
        if (gap >= 0 && gap <= 300_000) ttftSamples.push(gap);
      }
      const itemEnd = epochMillis(item.completedAt as WireTime);
      if (Number.isFinite(itemEnd) && itemEnd > prevEnd) prevEnd = itemEnd;
    }
  }
  const llmMs = wallMs > 0 ? Math.max(0, wallMs - toolMs - waitMs) : itemLlmMs;

  // Session generation speed: total output over derived LLM time, matching the
  // harness StatsLine definition. Falls back to the latest turn's effective
  // rate when no completed turn timing is available yet.
  const generationTps =
    llmMs > 0 && tokenStats.outputTokens > 0 ? tokenStats.outputTokens / (llmMs / 1000) : null;

  return {
    turns: userTurns > 0 ? userTurns : turns.length,
    steps,
    llmMs,
    toolMs,
    avgTtftMs:
      ttftSamples.length > 0
        ? ttftSamples.reduce((sum, value) => sum + value, 0) / ttftSamples.length
        : null,
    tps: generationTps ?? latestTurnTps,
  };
}

function aggregateTokenStats(statsList: ReadonlyArray<TurnTokenStats>): TokenStats {
  let totalTokens = 0;
  let inputTokens = 0;
  let cachedInputTokens = 0;
  let outputTokens = 0;
  for (const stats of statsList) {
    totalTokens += turnTokenTotal(stats);
    const input = stats.inputTokens ?? 0;
    inputTokens += input;
    cachedInputTokens += Math.min(stats.cachedInputTokens ?? 0, input);
    outputTokens += stats.outputTokens ?? 0;
  }
  return {
    totalTokens,
    inputTokens,
    cachedInputTokens,
    uncachedInputTokens: Math.max(0, inputTokens - cachedInputTokens),
    outputTokens,
    cacheHitPercent: inputTokens > 0 ? (cachedInputTokens / inputTokens) * 100 : null,
  };
}

function StatsPopover({
  title,
  headerValue,
  rows,
  align,
  progressPercent = null,
}: {
  readonly title: string;
  readonly headerValue: string;
  readonly rows: ReadonlyArray<{ readonly label: string; readonly value: string }>;
  readonly align: "left" | "center" | "right";
  readonly progressPercent?: number | null;
}) {
  return (
    <div
      className={cn(
        "absolute bottom-full z-30 mb-2 w-[320px] max-w-[85vw] rounded-xl border border-border/60 bg-popover/70 p-3 text-left shadow-2xl backdrop-blur-xl backdrop-saturate-150",
        align === "left" && "left-0",
        align === "center" && "left-1/2 -translate-x-1/2",
        align === "right" && "right-0",
      )}
    >
      <div className="flex items-baseline justify-between gap-3 border-b border-border/60 pb-2">
        <span className="text-xs font-medium text-foreground">{title}</span>
        <span className="font-mono text-xs tabular-nums text-foreground">{headerValue}</span>
      </div>
      {progressPercent !== null ? (
        <div
          role="progressbar"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(progressPercent)}
          className="mt-2.5 h-1.5 overflow-hidden rounded-full bg-foreground/10"
        >
          <div
            className="h-full rounded-full bg-gradient-to-r from-accent to-primary"
            style={{ width: `${Math.max(0, Math.min(100, progressPercent))}%` }}
          />
        </div>
      ) : null}
      <div className="flex flex-col gap-1.5 pt-2">
        {rows.map((row) => (
          <div key={row.label} className="flex items-baseline justify-between gap-3">
            <span className="text-xs text-muted-foreground">{row.label}</span>
            <span className="font-mono text-xs tabular-nums text-foreground">{row.value}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// oxlint-disable t3code/no-untranslated-copy -- technical metric labels, not localized UI copy
/** Harness-style status strip under the composer: turns/steps · tok/s, token totals, context %. */
export function ComposerStatsStrip({
  turns,
  items,
  liveTokenUsage,
}: {
  readonly turns: ReadonlyArray<OrchestrationV2ProviderTurn>;
  readonly items: ReadonlyArray<ComposerStatsItem>;
  readonly liveTokenUsage: OrchestrationV2ProviderTurnTokenUsage | null;
}) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const [openPanel, setOpenPanel] = useState<"session" | "tokens" | "context" | null>(null);

  // oxlint-disable-next-line t3code/no-unreasoned-state-sync -- keeps an outside-pointer listener in step with the open popover while mounted
  useEffect(() => {
    if (openPanel === null) return;
    const onPointerDown = (event: PointerEvent) => {
      if (wrapRef.current !== null && !wrapRef.current.contains(event.target as Node)) {
        setOpenPanel(null);
      }
    };
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, [openPanel]);

  const statsList = turns
    .map((turn) => computeTurnTokenStats(turn))
    .filter((stats): stats is TurnTokenStats => stats !== null && !hasNoTurnUsage(stats));
  const tokenStats = aggregateTokenStats(statsList);
  let latestTurnTps: number | null = null;
  for (let index = statsList.length - 1; index >= 0; index -= 1) {
    const tps = statsList[index]?.tps ?? null;
    if (tps !== null && tps > 0) {
      latestTurnTps = tps;
      break;
    }
  }
  const sessionStats = aggregateSessionStats(turns, items, tokenStats, latestTurnTps);

  const usedTokens = liveTokenUsage?.usedTokens ?? null;
  // Some providers never report maxTokens on the live snapshot. Fall back to
  // the most recent window size reported by an earlier turn in this thread.
  let fallbackMaxTokens: number | null = null;
  for (let index = turns.length - 1; index >= 0; index -= 1) {
    const reported = turns[index]?.tokenUsage?.maxTokens ?? null;
    if (reported !== null && reported > 0) {
      fallbackMaxTokens = reported;
      break;
    }
  }
  const reportedMaxTokens = liveTokenUsage?.maxTokens ?? null;
  const maxTokens = reportedMaxTokens ?? fallbackMaxTokens;
  const maxTokensIsFallback = reportedMaxTokens === null && fallbackMaxTokens !== null;
  const contextPercent =
    usedTokens !== null && maxTokens !== null && maxTokens > 0
      ? Math.min(100, (usedTokens / maxTokens) * 100)
      : null;

  const showSession = sessionStats.turns > 0 || sessionStats.tps !== null;
  const showTokens = tokenStats.totalTokens > 0;
  const showContext = usedTokens !== null;
  if (!showSession && !showTokens && !showContext) return null;

  const toggle = (panel: "session" | "tokens" | "context") => () =>
    setOpenPanel((current) => (current === panel ? null : panel));

  const groupClass =
    "relative inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 tabular-nums transition-colors hover:bg-foreground/5 hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring";

  return (
    <div
      ref={wrapRef}
      data-composer-stats-strip="true"
      className="pointer-events-auto relative z-10 flex flex-wrap items-center justify-center gap-x-3 gap-y-0.5 pt-1.5 text-2xs text-muted-foreground"
    >
      {showSession ? (
        <span className="relative inline-flex">
          <button type="button" className={groupClass} onClick={toggle("session")}>
            <GaugeIcon aria-hidden className="size-3.5" />
            <span>
              {sessionStats.turns} turns
              {sessionStats.steps > 0 ? ` ${sessionStats.steps} steps` : ""}
              {sessionStats.tps !== null ? ` · ${Math.round(sessionStats.tps)} tok/s` : ""}
            </span>
          </button>
          {openPanel === "session" ? (
            <StatsPopover
              align="left"
              title="Session statistics"
              headerValue={`${sessionStats.turns} turns ${sessionStats.steps} steps`}
              rows={[
                ...(sessionStats.llmMs > 0
                  ? [{ label: "LLM time", value: compactDuration(sessionStats.llmMs) }]
                  : []),
                ...(sessionStats.toolMs > 0
                  ? [{ label: "Tool time", value: compactDuration(sessionStats.toolMs) }]
                  : []),
                ...(sessionStats.avgTtftMs !== null
                  ? [
                      {
                        label: "Avg time to first token (TTFT)",
                        value: `${(sessionStats.avgTtftMs / 1000).toFixed(1)}s`,
                      },
                    ]
                  : []),
                ...(sessionStats.tps !== null
                  ? [
                      {
                        label: "Tokens per second (TPS)",
                        value: `${Math.round(sessionStats.tps)} tok/s`,
                      },
                    ]
                  : []),
              ]}
            />
          ) : null}
        </span>
      ) : null}

      {showTokens ? (
        <span className="relative inline-flex">
          <button type="button" className={groupClass} onClick={toggle("tokens")}>
            <DatabaseIcon aria-hidden className="size-3.5" />
            <span>
              {compactTokens(tokenStats.totalTokens)} tok
              {tokenStats.cacheHitPercent !== null
                ? ` · Cache hit ${Math.round(tokenStats.cacheHitPercent)}%`
                : ""}
            </span>
          </button>
          {openPanel === "tokens" ? (
            <StatsPopover
              align="center"
              title="Token usage"
              headerValue={`${group(tokenStats.totalTokens)} tok`}
              rows={[
                ...(tokenStats.cacheHitPercent !== null
                  ? [
                      {
                        label: "Cache hit",
                        value: `${Math.round(tokenStats.cacheHitPercent)}%`,
                      },
                    ]
                  : []),
                { label: "Uncached input", value: `${group(tokenStats.uncachedInputTokens)} tok` },
                { label: "Cached input", value: `${group(tokenStats.cachedInputTokens)} tok` },
                { label: "Output", value: `${group(tokenStats.outputTokens)} tok` },
              ]}
            />
          ) : null}
        </span>
      ) : null}

      {showContext ? (
        <span className="relative inline-flex">
          <button type="button" className={groupClass} onClick={toggle("context")}>
            <svg aria-hidden viewBox="0 0 14 14" className="size-3.5 -rotate-90">
              <circle
                cx="7"
                cy="7"
                r="5.5"
                fill="none"
                stroke="currentColor"
                strokeOpacity="0.25"
                strokeWidth="2"
              />
              {contextPercent !== null ? (
                <circle
                  cx="7"
                  cy="7"
                  r="5.5"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeDasharray={`${(contextPercent / 100) * 34.56} 34.56`}
                />
              ) : null}
            </svg>
            <span>
              {contextPercent !== null
                ? `${Math.round(contextPercent)}%`
                : `${compactTokens(usedTokens)} tok`}
            </span>
          </button>
          {openPanel === "context" ? (
            <StatsPopover
              align="right"
              progressPercent={contextPercent}
              title={
                contextPercent !== null
                  ? `${Math.round(contextPercent)}% of context used`
                  : "Context window"
              }
              headerValue={
                maxTokens !== null
                  ? `~${compactTokens(usedTokens)} / ${compactTokens(maxTokens)}`
                  : `${group(usedTokens ?? 0)} tok`
              }
              rows={[
                { label: "Used tokens", value: group(usedTokens ?? 0) },
                {
                  label: "Window size",
                  value:
                    maxTokens !== null
                      ? `${maxTokensIsFallback ? "~" : ""}${group(maxTokens)}`
                      : "-",
                },
                {
                  label: "Remaining",
                  value:
                    maxTokens !== null && usedTokens !== null
                      ? group(Math.max(0, Math.round(maxTokens - usedTokens)))
                      : "-",
                },
                ...(liveTokenUsage?.cachedInputTokens !== undefined &&
                liveTokenUsage.cachedInputTokens > 0
                  ? [
                      {
                        label: "Cached input (last call)",
                        value: `~${compactTokens(liveTokenUsage.cachedInputTokens)}`,
                      },
                    ]
                  : []),
              ]}
            />
          ) : null}
        </span>
      ) : null}
    </div>
  );
}
// oxlint-enable t3code/no-untranslated-copy
