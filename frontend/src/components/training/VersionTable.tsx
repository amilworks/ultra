import { usePhoneForm } from "@/components/layout/ScreenHeader";
import { Status, type StatusTone } from "@/components/ui/status";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import type { TrainingPhaseState } from "@/features/training/state";
import type { TrainingModelVersionRecord } from "@/types";
import { formatDay, formatMetric } from "./format";

const map50 = (version: TrainingModelVersionRecord): number | null => {
  const value = version.metrics?.map50;
  return typeof value === "number" && Number.isFinite(value) ? value : null;
};

/** Every version, newest first, and what each one is doing. The words come from the same phase as the step
    above the table, so the two can never disagree. */
export function VersionTable({
  versions,
  state,
  activatedAt,
}: {
  versions: TrainingModelVersionRecord[];
  state: TrainingPhaseState;
  activatedAt?: string | null;
}) {
  const describe = (version: TrainingModelVersionRecord): { tone: StatusTone; words: string } => {
    if (version.status === "active") {
      if (state.servesBuiltInOnly && !version.metadata?.is_baked) return { tone: "quiet", words: "Not used yet" };
      const since = activatedAt ?? version.activated_at;
      return { tone: "quiet", words: since ? `In use since ${formatDay(since)}` : "In use" };
    }
    if (version.status === "canary")
      return state.servesBuiltInOnly
        ? { tone: "quiet", words: "Trial waiting" }
        : { tone: "live", words: "In a live trial" };
    if (version.status === "candidate") {
      if (version.version_id !== state.candidate?.version_id) return { tone: "quiet", words: "Ready to compare" };
      if (state.phase === "candidate-passed") return { tone: "done", words: "Passed" };
      if (state.phase === "candidate-failed") return { tone: "bad", words: "Failed" };
      if (state.phase === "benchmark-running") return { tone: "live", words: "Comparing" };
      return { tone: "quiet", words: "Ready to compare" };
    }
    return { tone: "quiet", words: version.status === "rejected" ? "Set aside" : "Replaced" };
  };
  // On a phone the state goes under the name, so the numbers still fit beside it.
  const phone = usePhoneForm();
  const measured = versions.some((version) => map50(version) !== null);
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Version</TableHead>
          {phone ? null : <TableHead>State</TableHead>}
          {measured ? <TableHead numeric>mAP50</TableHead> : null}
          <TableHead numeric>Added</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {versions.map((version) => {
          const { tone, words } = describe(version);
          const stateWords = <Status tone={tone}>{words}</Status>;
          return (
            <TableRow key={version.version_id}>
              <TableCell className="max-md:py-2">
                <span className="block font-mono text-code [overflow-wrap:anywhere]">{version.version_id}</span>
                {phone ? stateWords : null}
                {version.metadata?.is_baked ? (
                  <span className="block text-caption text-muted-foreground">The model Ultra came with</span>
                ) : null}
              </TableCell>
              {phone ? null : <TableCell>{stateWords}</TableCell>}
              {measured ? <TableCell numeric>{formatMetric(map50(version))}</TableCell> : null}
              <TableCell numeric className="whitespace-nowrap">
                {formatDay(version.created_at)}
              </TableCell>
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
}
