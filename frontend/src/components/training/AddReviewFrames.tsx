import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Field, SearchField } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { MiddleTruncate } from "@/components/ui/middle-truncate";
import { Problem } from "@/components/ui/problem";
import { Progress } from "@/components/ui/progress";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { useActionFocus } from "@/hooks/use-action-focus";
import type { ReviewFrame } from "@/features/training/review";
import { trackReviewWrite } from "@/features/training/reviewRecovery";
import type { ApiClient } from "@/lib/api";
import type { ResourceRecord } from "@/types";

type ImportResult = { id: string; name: string; error?: string };
/** What went wrong, what to do about it, and the raw message for whoever wants it. */
type Trouble = { title: string; help: string; details?: string };
/** A file this dialog can say something about before it sends anything. */
class PredictionsProblem extends Error {}
const MAX_BATCH = 50;
/** The most images one collection holds. */
export const MAX_POOL = 1000;

// Own the dialog's search and pagination independently of the Resources tab.
// Keep earlier selections available as the visible query changes.
function useReviewResources(
  api: ApiClient,
  open: boolean,
  query: string,
  images: boolean,
  initial: ResourceRecord[],
) {
  const [known, setKnown] = useState<ResourceRecord[]>([]);
  const [page, setPage] = useState<{ query: string; rows: ResourceRecord[]; offset: number; more: boolean }>();
  const [request, setRequest] = useState({ query: "", offset: 0 });
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const offset = request.query === query && page?.query === query ? request.offset : 0;
  useEffect(() => {
    if (!open || !api.listResources) return;
    let stale = false;
    const timer = window.setTimeout(
      async () => {
        setLoading(true);
        setError("");
        try {
          const { resources, count } = await api.listResources({
            limit: 100,
            offset,
            query,
            ...(images ? { kind: "image" } : {}),
          });
          if (stale) return;
          const rows = resources.filter(
            (r) => !r.share_summary?.shared_with_me && r.share_summary?.share_status !== "shared_with_me",
          );
          setKnown((current) => Array.from(new Map([...current, ...rows].map((r) => [r.file_id, r])).values()));
          setPage((current) => ({
            query,
            rows: Array.from(
              new Map(
                [...(offset && current?.query === query ? current.rows : []), ...rows].map((r) => [
                  r.file_id,
                  r,
                ]),
              ).values(),
            ),
            offset: offset + resources.length,
            more: resources.length > 0 && (resources.length === 100 || offset + resources.length < count),
          }));
        } catch {
          if (!stale) setError("Ultra couldn’t load your resources.");
        } finally {
          if (!stale) setLoading(false);
        }
      },
      query ? 200 : 0,
    );
    return () => {
      stale = true;
      window.clearTimeout(timer);
    };
  }, [api, images, open, query, offset, request]);
  const visible =
    page?.query === query
      ? page.rows
      : initial.filter((r) => r.original_name.toLowerCase().includes(query.toLowerCase()));
  const all = Array.from(new Map([...initial, ...known].map((r) => [r.file_id, r])).values());
  const more =
    error || (page?.query === query && page.more) ? (
      <div className="flex min-h-(--control) items-center gap-1 px-1 text-small text-ink-secondary">
        {error && !loading ? <span role="alert">{error}</span> : null}
        <Button
          type="button"
          size="sm"
          variant="ghost"
          disabled={loading}
          onClick={() => setRequest({ query, offset: page?.query === query ? page.offset : 0 })}
        >
          {loading ? "Loading…" : error ? "Try again" : images ? "Show more images" : "Show more files"}
        </Button>
      </div>
    ) : null;
  return { visible, all, more, loading };
}

export function AddReviewFrames({
  apiClient,
  modelKey,
  resources,
  frames,
  ownerScope,
  open,
  onAdded,
  onOpenChange,
  onCloseAutoFocus,
}: {
  apiClient: ApiClient;
  modelKey: string;
  resources: ResourceRecord[];
  frames: ReviewFrame[];
  ownerScope: string;
  open: boolean;
  onAdded: (frames: ReviewFrame[]) => void;
  onOpenChange: (open: boolean) => void;
  /** The button that opens this belongs to the screen, so the screen takes the focus back. */
  onCloseAutoFocus: (event: Event) => void;
}) {
  const [sourceIds, setSourceIds] = useState<string[]>([]);
  const [query, setQuery] = useState("");
  const [method, setMethod] = useState<"suggest" | "manual" | "resource" | "file">("suggest");
  const [predictionId, setPredictionId] = useState("");
  const [predictions, setPredictions] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Trouble | null>(null);
  const [results, setResults] = useState<ImportResult[]>([]);
  const mounted = useRef(false);
  const importLock = useRef(false);
  const startedBy = useActionFocus(busy);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const [fileQuery, setFileQuery] = useState("");
  const images = useReviewResources(apiClient, open, query, true, resources);
  const files = useReviewResources(apiClient, open && method === "resource", fileQuery, false, resources);
  const available = (r: ResourceRecord) =>
    /\.jpe?g$/i.test(r.original_name) &&
    !frames.some((f) => f.resource_id === r.file_id || (r.sha256 && f.source_sha256 === r.sha256));
  const visible = images.visible.filter(available);
  const selected = images.all.filter((r) => available(r) && sourceIds.includes(r.file_id));
  const predictionResources = files.visible.filter((r) => /\.json$/i.test(r.original_name));
  const predictionResource = files.all.find((r) => r.file_id === predictionId);
  const sourceReady =
    method === "suggest" ||
    method === "manual" ||
    (method === "resource" ? !!predictionResource : !!predictions);
  const capacity = Math.min(MAX_BATCH, Math.max(0, MAX_POOL - frames.length));

  const changeOpen = (next: boolean) => {
    if (importLock.current) return;
    onOpenChange(next);
    setError(null);
    setResults([]);
  };
  const toggle = (id: string, checked: boolean) => {
    setSourceIds((previous) =>
      checked ? [...new Set([...previous, id])].slice(0, capacity) : previous.filter((value) => value !== id),
    );
  };
  const add = async () => {
    if (!selected.length || !sourceReady || importLock.current) return;
    importLock.current = true;
    startedBy();
    setBusy(true);
    setError(null);
    setResults([]);
    const batch = [...selected];
    const run = async () => {
      const confirmed: ReviewFrame[] = [],
        outcomes: ImportResult[] = [];
      let payload: unknown;
      try {
        if (method === "file" && predictions) {
          if (predictions.size > 8_000_000)
            throw new PredictionsProblem("Choose a predictions JSON file smaller than 8 MB.");
          payload = JSON.parse(await predictions.text());
          if (!payload || typeof payload !== "object" || Array.isArray(payload))
            throw new PredictionsProblem("Choose a RareSpot predictions file.");
          if (
            batch.length > 1 &&
            (!payload ||
              typeof payload !== "object" ||
              !Array.isArray((payload as { predictions?: unknown }).predictions))
          ) {
            throw new PredictionsProblem(
              "For several images, use a RareSpot file with a predictions array that identifies each source. A boxes-only file can annotate one image at a time.",
            );
          }
        }
        for (const source of batch) {
          if (!mounted.current) break;
          try {
            const frame =
              method === "resource"
                ? await apiClient.createTrainingReviewFrame(modelKey, source.file_id, [], predictionId)
                : await apiClient.createTrainingReviewFrame(
                    modelKey,
                    source.file_id,
                    [],
                    undefined,
                    method === "suggest"
                      ? { auto_suggest: true }
                      : method === "file"
                        ? { predictions_json: payload }
                        : undefined,
                  );
            if (!mounted.current) break;
            confirmed.push(frame);
            outcomes.push({ id: source.file_id, name: source.original_name });
          } catch (cause) {
            if (!mounted.current) break;
            outcomes.push({
              id: source.file_id,
              name: source.original_name,
              error:
                cause instanceof Error ? cause.message : "Save not confirmed. Retry to recover this frame.",
            });
          }
          setResults([...outcomes]);
        }
        if (!mounted.current) return;
        if (confirmed.length) onAdded(confirmed);
        const failed = outcomes.filter((result) => result.error);
        setSourceIds(failed.map((result) => result.id));
        if (failed.length) {
          setError({
            title: `${confirmed.length} added · ${failed.length} ${failed.length === 1 ? "needs" : "need"} another try`,
            help: `${failed.length === 1 ? "It’s" : "They’re"} still selected. Nothing you already reviewed has changed.`,
            details: failed.map((result) => `${result.name}: ${result.error}`).join("\n"),
          });
        } else {
          onOpenChange(false);
          setPredictions(null);
          setQuery("");
        }
      } catch (cause) {
        if (mounted.current)
          setError({
            title: "Ultra can’t use this predictions file",
            ...(cause instanceof PredictionsProblem
              ? { help: cause.message }
              : {
                  help: "Choose the predictions.json that RareSpot wrote.",
                  details: cause instanceof Error ? cause.message : undefined,
                }),
          });
      } finally {
        importLock.current = false;
        if (mounted.current) setBusy(false);
      }
    };
    await trackReviewWrite(ownerScope, run());
  };

  return (
    <Dialog open={open} onOpenChange={changeOpen}>
      <DialogContent showCloseButton={!busy} onCloseAutoFocus={onCloseAutoFocus}>
        <DialogHeader>
          <DialogTitle>Add survey frames</DialogTitle>
          <DialogDescription>Choose JPEGs from Resources.</DialogDescription>
        </DialogHeader>
        <div className="grid min-w-0 gap-2">
          <SearchField
            aria-label="Search survey images"
            placeholder="Search images"
            value={query}
            disabled={busy}
            onChange={(e) => setQuery(e.target.value)}
            onClear={() => setQuery("")}
          />
          <div
            className="grid max-h-[min(15rem,30dvh)] min-h-20 content-start overflow-y-auto rounded-card border border-line p-1"
            role="group"
            aria-label="Survey images"
          >
            {visible.map((resource) => (
              <Label
                key={resource.file_id}
                className="min-h-(--control) min-w-0 gap-3 rounded-row px-2 text-body transition-colors hover:bg-(--fill-1)"
              >
                <Checkbox
                  aria-label={resource.original_name}
                  className="focus-visible:-outline-offset-2"
                  checked={sourceIds.includes(resource.file_id)}
                  disabled={busy || (selected.length >= capacity && !sourceIds.includes(resource.file_id))}
                  onCheckedChange={(checked) => toggle(resource.file_id, checked === true)}
                />
                <MiddleTruncate className="flex-1">{resource.original_name}</MiddleTruncate>
              </Label>
            ))}
            {!visible.length && (images.loading || !images.more) && (
              <p className="px-2 py-2 text-small text-muted-foreground">
                {images.loading
                  ? "Searching…"
                  : "No new JPEGs here. Try another search, or add images in Resources."}
              </p>
            )}
            {images.more}
          </div>
          <div className="flex min-h-(--control-in) items-center gap-1 text-small text-ink-secondary">
            <span className="mr-auto tabular-nums">
              {selected.length} selected · up to {capacity}
            </span>
            <Button
              variant="ghost"
              size="sm"
              disabled={busy || !visible.length}
              onClick={() =>
                setSourceIds((ids) =>
                  [...new Set([...ids, ...visible.map((r) => r.file_id)])].slice(0, capacity),
                )
              }
            >
              Select visible
            </Button>
            <Button
              variant="ghost"
              size="sm"
              disabled={busy || !selected.length}
              onClick={() => setSourceIds([])}
            >
              Clear
            </Button>
          </div>
        </div>
        <Field label="Starting annotations" htmlFor="training-review-method">
          <Select
            value={method}
            disabled={busy}
            onValueChange={(next) => {
              setMethod(next as typeof method);
              setError(null);
            }}
          >
            <SelectTrigger id="training-review-method" className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="suggest">Find suggestions with RareSpot</SelectItem>
              <SelectItem value="manual">Annotate manually</SelectItem>
              <SelectItem value="resource">Predictions in Resources</SelectItem>
              <SelectItem value="file">Upload predictions JSON</SelectItem>
            </SelectContent>
          </Select>
        </Field>
        {method === "resource" && (
          <Field
            label="Prediction file"
            htmlFor="training-review-prediction-resource"
            help="Choose predictions.json from a RareSpot run. Each image is matched to its own boxes."
          >
            <SearchField
              aria-label="Search prediction files"
              placeholder="Search files"
              value={fileQuery}
              disabled={busy}
              onChange={(e) => {
                setFileQuery(e.target.value);
                setPredictionId("");
              }}
              onClear={() => {
                setFileQuery("");
                setPredictionId("");
              }}
            />
            <Select
              value={predictionId}
              disabled={busy || !predictionResources.length}
              onValueChange={setPredictionId}
            >
              <SelectTrigger
                id="training-review-prediction-resource"
                aria-describedby="training-review-prediction-resource-note"
                className="w-full"
              >
                <SelectValue
                  placeholder={
                    predictionResources.length || files.loading ? "Choose predictions" : "No JSON files here"
                  }
                />
              </SelectTrigger>
              <SelectContent>
                {predictionResources.map((r) => (
                  <SelectItem key={r.file_id} value={r.file_id}>
                    {r.original_name} · {new Date(r.created_at).toLocaleDateString()}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            {files.more}
          </Field>
        )}
        {method === "file" && (
          <Field
            label="Predictions JSON"
            htmlFor="training-review-predictions"
            help="A RareSpot predictions.json can hold boxes for several images. A file with only boxes fits one image."
          >
            <Input
              id="training-review-predictions"
              aria-describedby="training-review-predictions-note"
              type="file"
              className="text-body"
              accept=".json,application/json"
              disabled={busy}
              onChange={(e) => {
                setPredictions(e.target.files?.[0] ?? null);
                setError(null);
              }}
            />
          </Field>
        )}
        {busy && (
          <Progress
            yours
            label="Adding frames"
            value={results.length}
            max={selected.length}
            detail={`${results.length} of ${selected.length}`}
          />
        )}
        {error && (
          <Problem title={error.title} details={error.details}>
            {error.help}
          </Problem>
        )}
        <DialogFooter>
          <Button variant="ghost" onClick={() => changeOpen(false)} disabled={busy}>
            Cancel
          </Button>
          <Button onClick={() => void add()} disabled={!selected.length || !sourceReady || busy}>
            {busy
              ? "Adding…"
              : selected.length
                ? `Add ${selected.length} ${selected.length === 1 ? "frame" : "frames"}`
                : "Add frames"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
