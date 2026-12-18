import { decodeTrainingJobProgress, type TrainingJobProgress } from "./jobs";
export type ReviewClass = "prairie_dog" | "burrow";
export type ReviewBox = { x: number; y: number; width: number; height: number };
export type ReviewProposal = {
  id: string;
  class_name: ReviewClass;
  box: ReviewBox;
  confidence?: number;
  stability?: number;
};
export type ReviewAnnotation = Omit<ReviewProposal, "confidence" | "stability"> & {
  decision: "accepted" | "rejected" | "deferred";
};
export type ReviewPredictionSource = { resource_id: string; sha256: string; original_name: string };
export type ReviewFrame = {
  frame_id: string;
  model_key: string;
  resource_id: string;
  source_name: string;
  source_sha256: string;
  width: number;
  height: number;
  provenance: string;
  suggestion?: { version_id: string; weights_sha256: string; phash: string; revision: number; job_id: string };
  prediction_source?: ReviewPredictionSource;
  proposals: ReviewProposal[];
  annotations: ReviewAnnotation[];
  status: "draft" | "complete";
  revision: number;
  created_at: string;
  updated_at: string;
};
export type ReviewUpdate = {
  mutation_id: string;
  expected_revision: number;
  annotations: ReviewAnnotation[];
  status: "draft" | "complete";
  full_frame_reviewed: boolean;
};
export type ReviewReceipt = { mutation_id: string; frame: ReviewFrame };
export type ReviewPage = {
  active_version?: string;
  scoring_job?: TrainingJobProgress | null;
  owner_id: string;
  frames: ReviewFrame[];
  has_more: boolean;
  offset: number;
};
export type ReviewItem = { key: string; frame: ReviewFrame; proposal: ReviewProposal | null };

const object = (value: unknown): Record<string, unknown> => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid review response.");
  return value as Record<string, unknown>;
};
const string = (value: unknown): string => {
  if (typeof value !== "string" || !value.trim()) throw new Error("Invalid review identity.");
  return value;
};
const number = (value: unknown): number => {
  if (typeof value !== "number" || !Number.isFinite(value)) throw new Error("Invalid review coordinates.");
  return value;
};
export const reviewClassName = (value: ReviewClass) => (value === "burrow" ? "Burrow" : "Prairie dog");
export const validBox = (box: ReviewBox, width: number, height: number, minimum = 2) =>
  Object.values(box).every(Number.isFinite) &&
  box.x >= 0 &&
  box.y >= 0 &&
  box.width >= minimum &&
  box.height >= minimum &&
  box.x + box.width <= width + 0.001 &&
  box.y + box.height <= height + 0.001;

function decodeProposal(value: unknown, width: number, height: number): ReviewProposal {
  const row = object(value),
    raw = object(row.box);
  const box = { x: number(raw.x), y: number(raw.y), width: number(raw.width), height: number(raw.height) };
  if (!validBox(box, width, height, 1) || !["prairie_dog", "burrow"].includes(String(row.class_name)))
    throw new Error("Invalid review annotation.");
  const result: ReviewProposal = { id: string(row.id), class_name: row.class_name as ReviewClass, box };
  if (row.confidence !== undefined) {
    result.confidence = number(row.confidence);
    if (result.confidence < 0 || result.confidence > 1) throw new Error("Invalid confidence.");
  }
  if (row.stability !== undefined) {
    result.stability = number(row.stability);
    if (result.stability < 0 || result.stability > 1) throw new Error("Invalid prediction stability.");
  }
  return result;
}

export function decodeReviewFrame(value: unknown): ReviewFrame {
  const row = object(value),
    width = number(row.width),
    height = number(row.height),
    revision = number(row.revision);
  if (
    !Number.isInteger(width) ||
    !Number.isInteger(height) ||
    width < 1 ||
    height < 1 ||
    !Number.isSafeInteger(revision) ||
    revision < 1 ||
    !["draft", "complete"].includes(String(row.status)) ||
    !Array.isArray(row.proposals) ||
    !Array.isArray(row.annotations)
  )
    throw new Error("Invalid review frame.");
  const proposals = row.proposals.map((p) => decodeProposal(p, width, height));
  const annotations = row.annotations.map((value) => {
    const a = object(value);
    if (!["accepted", "rejected", "deferred"].includes(String(a.decision)))
      throw new Error("Invalid review decision.");
    return { ...decodeProposal(a, width, height), decision: a.decision as ReviewAnnotation["decision"] };
  });
  for (const rows of [proposals, annotations])
    if (new Set(rows.map((r) => r.id)).size !== rows.length) throw new Error("Duplicate annotation identity.");
  let predictionSource: ReviewPredictionSource | undefined;
  if (row.prediction_source != null) {
    const origin = object(row.prediction_source),
      sha = string(origin.sha256);
    if (!/^[a-f0-9]{64}$/i.test(sha)) throw new Error("Invalid prediction source digest.");
    predictionSource = {
      resource_id: string(origin.resource_id),
      sha256: sha,
      original_name: string(origin.original_name),
    };
  }
  let suggestion: ReviewFrame["suggestion"];
  if (row.suggestion != null) {
    const source = object(row.suggestion);
    const version = source.version_id === "" ? "" : string(source.version_id);
    suggestion = {
      revision: number(source.revision),
      version_id: version,
      weights_sha256: version ? string(source.weights_sha256) : "",
      phash: version ? string(source.phash) : "",
      job_id: version ? string(source.job_id) : "",
    };
    if (
      version &&
      (!/^[a-f0-9]{16}$/.test(suggestion.phash) || !/^[a-f0-9]{64}$/.test(suggestion.weights_sha256))
    )
      throw new Error("Invalid model prediction identity.");
  }
  return {
    ...(suggestion && { suggestion }),
    frame_id: string(row.frame_id),
    model_key: string(row.model_key),
    resource_id: string(row.resource_id),
    source_name: string(row.source_name),
    source_sha256: string(row.source_sha256),
    provenance: string(row.provenance),
    width,
    height,
    revision,
    status: row.status as ReviewFrame["status"],
    proposals,
    annotations,
    ...(predictionSource ? { prediction_source: predictionSource } : {}),
    created_at: string(row.created_at),
    updated_at: string(row.updated_at),
  };
}

export function decodeReviewPage(value: unknown, modelKey: string): ReviewPage {
  const row = object(value);
  if (!Array.isArray(row.frames) || typeof row.has_more !== "boolean") throw new Error("Invalid review queue.");
  const frames = row.frames.map(decodeReviewFrame);
  if (frames.some((frame) => frame.model_key !== modelKey)) throw new Error("The review queue belongs to a different model.");
  return {
    active_version: row.active_version ? string(row.active_version) : undefined,
    scoring_job: row.scoring_job ? decodeTrainingJobProgress(row.scoring_job, { modelKey }) : null,
    owner_id: string(row.owner_id),
    frames,
    has_more: row.has_more,
    offset: number(row.offset),
  };
}

export function decodeReviewReceipt(
  value: unknown,
  frameId: string,
  model: string,
  request: ReviewUpdate,
): ReviewReceipt {
  const row = object(value),
    frame = decodeReviewFrame(row.frame);
  const canonical = (rows: ReviewAnnotation[]) =>
    JSON.stringify(
      rows
        .map((a) => [a.id, a.decision, a.class_name, a.box.x, a.box.y, a.box.width, a.box.height])
        .sort((a, b) => String(a[0]).localeCompare(String(b[0]))),
    );
  if (
    row.mutation_id !== request.mutation_id ||
    frame.frame_id !== frameId ||
    frame.model_key !== model ||
    frame.revision !== request.expected_revision + 1 ||
    frame.status !== request.status ||
    canonical(frame.annotations) !== canonical(request.annotations)
  )
    throw new Error("The save response could not be verified. Retry this decision to recover its receipt.");
  return { mutation_id: request.mutation_id, frame };
}

export function needsScore(frame: ReviewFrame, version?: string) {
  return (
    !!version &&
    frame.status === "draft" &&
    !frame.annotations.length &&
    frame.suggestion?.revision === frame.revision &&
    frame.suggestion.version_id !== version
  );
}

// Detector confidence is a ranking signal, not a calibrated error probability.
// Use the strongest unresolved question per image so dense scenes don't dominate.
export function uncertainty(p: ReviewProposal) {
  const q = p.confidence;
  const entropy = q == null ? 0.5 : q === 0 || q === 1 ? 0 : -q * Math.log2(q) - (1 - q) * Math.log2(1 - q);
  return p.stability == null ? entropy : 0.7 * entropy + 0.3 * (1 - p.stability);
}

export function pendingBoxes(f: ReviewFrame) {
  const seen = new Set(f.annotations.map((a) => a.id));
  return f.proposals.filter((p) => !seen.has(p.id)).sort((a, b) => uncertainty(b) - uncertainty(a));
}

export function deferredFrame(f: ReviewFrame) {
  return f.status === "draft" && f.annotations.some((a) => a.decision === "deferred");
}

function similar(a: ReviewFrame, b: ReviewFrame) {
  const x = a.suggestion?.phash,
    y = b.suggestion?.phash;
  if (x && y) {
    let distance = 0;
    for (let i = 0; i < 16; i++)
      distance += [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4][parseInt(x[i], 16) ^ parseInt(y[i], 16)];
    return distance < 6;
  }
  const flight = (f: ReviewFrame) => f.source_name.match(/^(.+)__\d+\.jpe?g$/i)?.[1];
  return !!flight(a) && flight(a) === flight(b);
}

// Stable, reproducible exploration. Recompute after each completed image so
// that the reserved slots survive reloads and interleaved human decisions.
export function buildReviewQueue(frames: ReviewFrame[], version?: string): ReviewItem[] {
  const complete = frames
    .filter((f) => f.status === "complete")
    .sort((a, b) => b.updated_at.localeCompare(a.updated_at));
  const recent = complete.slice(0, 4);
  const pool = frames
    .filter((f) => f.status === "draft" && !needsScore(f, version) && !deferredFrame(f))
    .map((frame) => {
      const proposal = pendingBoxes(frame)[0] ?? null;
      return {
        frame,
        proposal,
        key: frame.frame_id + "/" + (proposal?.id ?? "frame"),
        rank: frame.annotations.length ? 2 : proposal ? uncertainty(proposal) : 0,
      };
    })
    .sort((a, b) => b.rank - a.rank || a.frame.source_sha256.localeCompare(b.frame.source_sha256));
  const result: ReviewItem[] = [];
  while (pool.length) {
    const slot = complete.length + result.length + 1;
    let i = 0;
    if (pool[0].rank < 2) {
      if (slot % 5 === 0) {
        // Alternate auditing empty images with a hash sample from all scores.
        const empty = slot % 10 === 5 && pool.some((x) => !x.proposal);
        i = pool.reduce(
          (best, x, n) =>
            (!empty || !x.proposal) && (best < 0 || x.frame.source_sha256 < pool[best].frame.source_sha256)
              ? n
              : best,
          -1,
        );
      } else {
        i = pool.slice(0, 32).findIndex((x) => !recent.some((r) => similar(r, x.frame)));
      }
    }
    const [item] = pool.splice(Math.max(0, i), 1);
    result.push(item);
    recent.unshift(item.frame);
    if (recent.length > 4) recent.pop();
  }
  return result;
}

// Linear in proposals + annotations: a frame may carry thousands of each.
export const frameCanComplete = (frame: ReviewFrame) => {
  if (frame.status !== "draft") return false;
  const decided = new Map(frame.annotations.map((a) => [a.id, a.decision]));
  return (
    frame.proposals.every((p) => {
      const decision = decided.get(p.id);
      return decision !== undefined && decision !== "deferred";
    }) &&
    frame.annotations.every(
      (a) =>
        a.decision !== "deferred" && (a.decision !== "accepted" || validBox(a.box, frame.width, frame.height)),
    )
  );
};
