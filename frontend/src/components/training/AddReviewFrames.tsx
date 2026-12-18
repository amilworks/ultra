import { useEffect, useRef, useState } from "react";
import { FileJson, Plus } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Label } from "@/components/ui/label";
import { Input } from "@/components/ui/input";
import type { ReviewFrame } from "@/features/training/review";
import { trackReviewWrite } from "@/features/training/reviewRecovery";
import type { ApiClient } from "@/lib/api";
import type { ResourceRecord } from "@/types";

type ImportResult = { id: string; name: string; error?: string };
const MAX_BATCH = 50;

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
          if (!stale) setError("Couldn’t load Resources. Try again.");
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
      <Button
        type="button"
        size="sm"
        variant="ghost"
        disabled={loading}
        onClick={() => setRequest({ query, offset: page?.query === query ? page.offset : 0 })}
      >
        {error || (loading ? "Loading…" : images ? "Show more images" : "Show more files")}
      </Button>
    ) : null;
  return { visible, all, more, loading };
}

export function AddReviewFrames({
  apiClient,
  modelKey,
  resources,
  frames,
  disabled,
  ownerScope,
  onAdded,
  onOpenChange,
}: {
  apiClient: ApiClient;
  modelKey: string;
  resources: ResourceRecord[];
  frames: ReviewFrame[];
  disabled: boolean;
  ownerScope: string;
  onAdded: (frames: ReviewFrame[]) => void;
  onOpenChange: (open: boolean) => void;
}) {
  const [open, setOpen] = useState(false);
  const [sourceIds, setSourceIds] = useState<string[]>([]);
  const [query, setQuery] = useState("");
  const [method, setMethod] = useState<"suggest" | "manual" | "resource" | "file">("suggest");
  const [predictionId, setPredictionId] = useState("");
  const [predictions, setPredictions] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<ImportResult[]>([]);
  const mounted = useRef(false);
  const importLock = useRef(false);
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
  const capacity = Math.min(MAX_BATCH, Math.max(0, 1000 - frames.length));

  const changeOpen = (next: boolean) => {
    if (importLock.current) return;
    setOpen(next);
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
            throw new Error("Choose a predictions JSON file smaller than 8 MB.");
          payload = JSON.parse(await predictions.text());
          if (!payload || typeof payload !== "object" || Array.isArray(payload))
            throw new Error("Choose a RareSpot predictions file.");
          if (
            batch.length > 1 &&
            (!payload ||
              typeof payload !== "object" ||
              !Array.isArray((payload as { predictions?: unknown }).predictions))
          ) {
            throw new Error(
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
          setError(
            `${confirmed.length} added · ${failed.length} need another try. Already saved reviews are preserved.`,
          );
        } else {
          setOpen(false);
          onOpenChange(false);
          setPredictions(null);
          setQuery("");
        }
      } catch (cause) {
        if (mounted.current)
          setError(cause instanceof Error ? cause.message : "Could not read these predictions.");
      } finally {
        importLock.current = false;
        if (mounted.current) setBusy(false);
      }
    };
    await trackReviewWrite(ownerScope, run());
  };

  return (
    <Dialog open={open} onOpenChange={changeOpen}>
      <DialogTrigger asChild>
        <Button
          variant="outline"
          size="sm"
          disabled={disabled || !capacity}
          title={!capacity ? "Collection full · 1,000 images" : undefined}
        >
          <Plus aria-hidden />
          Add frames
        </Button>
      </DialogTrigger>
      <DialogContent className="training-add-dialog">
        <DialogHeader>
          <DialogTitle>Add survey frames</DialogTitle>
          <DialogDescription>
            Choose JPEGs from Resources. RareSpot can find prairie dogs and burrows for you to check.
          </DialogDescription>
        </DialogHeader>
        <>
          <div className="training-review-field">
            <Label htmlFor="training-review-search">Survey images</Label>
            <Input
              id="training-review-search"
              placeholder="Filter images…"
              value={query}
              disabled={busy}
              onChange={(e) => setQuery(e.target.value)}
            />
            <div className="training-review-import-selection">
              <span>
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
            <div className="training-review-source-list" role="group" aria-label="Survey images">
              {visible.map((resource) => (
                <Label key={resource.file_id} className="training-review-source-option">
                  <Checkbox
                    checked={sourceIds.includes(resource.file_id)}
                    disabled={busy || (selected.length >= capacity && !sourceIds.includes(resource.file_id))}
                    onCheckedChange={(checked) => toggle(resource.file_id, checked === true)}
                  />
                  <span>{resource.original_name}</span>
                </Label>
              ))}
              {!visible.length && (
                <p>
                  {images.loading
                    ? "Searching…"
                    : "No new JPEGs here. Try another search or add images in Resources."}
                </p>
              )}
              {images.more}
            </div>
          </div>
          <div className="training-review-field">
            <Label htmlFor="training-review-method">Starting annotations</Label>
            <select
              id="training-review-method"
              value={method}
              disabled={busy}
              onChange={(e) => {
                setMethod(e.target.value as typeof method);
                setError(null);
              }}
            >
              <option value="suggest">Find suggestions with RareSpot</option>
              <option value="manual">Annotate manually</option>
              <option value="resource">Predictions in Resources</option>
              <option value="file">Upload predictions JSON</option>
            </select>
          </div>
          {method === "resource" && (
            <div className="training-review-field">
              <Label htmlFor="training-review-prediction-resource">
                <FileJson aria-hidden size={15} />
                Prediction file
              </Label>
              <Input
                aria-label="Find prediction files"
                placeholder="Search files…"
                value={fileQuery}
                onChange={(e) => {
                  setFileQuery(e.target.value);
                  setPredictionId("");
                }}
              />
              <select
                id="training-review-prediction-resource"
                value={predictionId}
                disabled={busy}
                onChange={(e) => setPredictionId(e.target.value)}
              >
                <option value="">Choose predictions</option>
                {predictionResources.map((r) => (
                  <option key={r.file_id} value={r.file_id}>
                    {r.original_name} · {new Date(r.created_at).toLocaleDateString()}
                  </option>
                ))}
              </select>
              {files.more}
              <p>Choose predictions.json from a RareSpot run. Each image is matched to its own boxes.</p>
            </div>
          )}
          {method === "file" && (
            <div className="training-review-field">
              <Label htmlFor="training-review-predictions">
                <FileJson aria-hidden size={15} />
                Predictions JSON
              </Label>
              <Input
                id="training-review-predictions"
                type="file"
                accept=".json,application/json"
                disabled={busy}
                onChange={(e) => {
                  setPredictions(e.target.files?.[0] ?? null);
                  setError(null);
                }}
              />
              <p>
                RareSpot predictions.json can supply boxes for several images. A boxes-only JSON file applies to
                one selected image.
              </p>
            </div>
          )}
        </>
        {results.length > 0 && (
          <div className="training-review-import-results" aria-live="polite">
            <p>
              {results.length} processed · {results.filter((r) => !r.error).length} added
            </p>
            <ul>
              {results.map((result) => (
                <li key={result.id}>
                  <span>{result.name}</span>
                  <span>{result.error || "Added"}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
        {error && (
          <p role="alert" className="training-inline-error">
            {error}
          </p>
        )}
        <DialogFooter>
          <Button variant="ghost" onClick={() => changeOpen(false)} disabled={busy}>
            Cancel
          </Button>
          <Button onClick={() => void add()} disabled={!selected.length || !sourceReady || busy}>
            {busy
              ? `Adding frames… ${results.length} / ${selected.length}`
              : `Add ${selected.length || ""} ${selected.length === 1 ? "frame" : "frames"}`}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
