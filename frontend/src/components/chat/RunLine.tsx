import { formatElapsed, formatTokens } from "@/lib/format";
import type { RunTokenUsage } from "@/types";

import { MountedFold } from "./Fold";

export type RunLineProps = {
  /** The turn's accumulated chain-of-thought, empty when there is none to show. */
  reasoning: string;
  durationSeconds?: number | null;
  tokenUsage: RunTokenUsage | null;
};

/* What a finished answer cost, in one line above it: how long, how many tokens. Opening it shows the
   reasoning and where the tokens went. */
export function RunLine({ reasoning, durationSeconds, tokenUsage }: RunLineProps) {
  const text = reasoning.trim();
  const duration = formatElapsed(durationSeconds);
  const thought = duration ? `Thought for ${duration}` : text ? "Thought process" : null;
  const tokens = tokenUsage ? `${formatTokens(tokenUsage.total_tokens)} tokens` : null;
  if (!thought && !tokens) {
    return null;
  }

  const line = (
    <span className="min-w-0 truncate">
      {thought}
      {tokens ? (
        <span className="text-small proportional-nums">
          {thought ? "\u2002·\u2002" : null}
          {tokens}
        </span>
      ) : null}
    </span>
  );
  if (!text && !tokenUsage) {
    return <p className="chat-run-line">{line}</p>;
  }

  return (
    <MountedFold summary={line}>
      {text ? <div className="reasoning-trace-body">{text}</div> : null}
      {tokenUsage ? (
        <p className="text-caption text-muted-foreground">
          {tokenUsage.input_tokens.toLocaleString()} tokens in, {tokenUsage.output_tokens.toLocaleString()} out
          {tokenUsage.model ? ` · ${tokenUsage.model}` : null}
        </p>
      ) : null}
    </MountedFold>
  );
}
