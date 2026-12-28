# RareSpot review and model updates

Start in **Training → Review → Add frames**. Select original survey JPEGs. RareSpot can suggest boxes, or you can start without suggestions or supply predictions. Check each outlined object with **Y** or **N**, correct its box or label with **B**, and use **S** to set an uncertain image aside. **Z** undoes the last saved change. Check the entire image for missed objects before completing it. An image with no confirmed objects becomes a negative example only after that check.

**Training & versions → My reviews** shows the current collection. **Check reviews** verifies a snapshot and leaves the running model unchanged. When all requirements pass, **Train a new version** starts a separate candidate. Compare both versions on the same fixed test images before a live trial or switch. The BisQue source has its own data and checks.

## Selection rule

The review unit is an image. A box score ranks questions within it. For confidence `q`, the heuristic uses binary entropy in bits. When perturbation survival `s` is available, it uses `0.7 H(q) + 0.3 (1 - s)`. Missing confidence gets a neutral 0.5. Confidence is an object detector score, so entropy is a proxy for uncertainty. The coefficients and exploration rate are starting choices.

Finish an image already in progress first. Rank remaining images by their highest unanswered box score. Among the first 32, prefer a source that differs from the four most recent selections. Similarity uses fewer than six differing bits in the 64-bit perceptual hash, with a flight-name fallback. Every fifth position takes an image by source digest, alternating between images with no boxes and the entire remaining pool. A deferred image remains in Later until resolved. User selection and finishing an in-progress image can change the realized mix.

The method combines ideas from [Yang et al., CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Yang_Plug_and_Play_Active_Learning_for_Object_Detection_CVPR_2024_paper.pdf) and [Elezi et al., CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Elezi_Not_All_Labels_Are_Equal_Rationalizing_the_Labeling_Costs_for_CVPR_2022_paper.pdf). Ultra implements its own heuristic. Its benefit needs measurement on these surveys.

## Data and training

- Coordinates are pixels of the original unrotated source. Each accepted side must be at least two pixels. An unlabeled tile intersecting a target is ineligible as background.
- Upload prediction rows with the exact managed input filename or the source resource ID. Include source SHA-256, width and height when known. A local boxes-only file can be assigned to one selected image. Manual and imported reviews keep their boxes when the model changes.
- Scoring uses a leased job and the active checkpoint. The receipt records the version, weights SHA-256 and perceptual hash, and the job keeps the inference settings (confidence and IoU thresholds, tile size and overlap, stability). Only explicitly opted-in, untouched drafts can be refreshed. The job covers at most 16 images and 100 million source pixels. A collection holds up to 1,000 images. Snapshot copies are bounded at 2 GiB.
- Checks bind the owner, completed source bytes, label XML and revisions to the active version and the frozen test set. A repeated check compares current accepted labels against the owner’s last successful training input. Source hash, class and coordinates define label identity. A changed box counts once. Reopening an unchanged image earns no extra credit.
- Fine-tuning groups frames before tiling. A shared flight prefix such as `EnrNE_Day2_Run1__0211.JPG`, identical bytes, near-identical perceptual hashes or GPS centers within 200 m link whole groups. Validation takes whole groups, smallest first, until at least 10% of labeled tiles are held out, and always leaves one group for training. When that holds out less than 10%, for example one small flight beside a large one, the manifest records a `low_validation_share` warning. A review collection needs at least two independent groups. A BisQue pool that forms a single group validates on whole frames instead and records a `single_source_group` warning. The dataset manifest records the split unit and per-split tile and label counts, and its SHA-256 is part of the candidate's provenance with the weights SHA-256. The training job's receipt, and the provenance of a BisQue candidate, also report the split unit, the share of labeled tiles held out and the warnings. A redelivered training job keeps the dataset it first assembled, even if its inputs changed since. These checks cannot establish geographic independence for arbitrarily renamed images without location data. Preserve original flight names and EXIF. Use genuinely separate flights for final evaluation.
- The seeded gate requires 50 new or changed completed images, 200 new labels including at least 20 of each class, and three days between successful training runs. In the BisQue source, new is what a sync finds beyond the counts that the last successful training used. The current version must pass the independent benchmark. The server re-reads the gate policy for every readiness check and dispatch.

## Which version answers a run

Before its first sandbox container, a run asks the control plane once which version answers it: the active one, or for one run in ten the version on a live trial. The worker checks the file against the SHA-256 registered with the version and mounts it read-only. The detector names the version and the SHA-256 of its weights in `report.md`, in `predictions.json` and in the summary the agent reads. A trial run counts once the detector has finished on the trial version.

The weights built into the sandbox image answer instead when the control plane names no version or does not reply, when no SHA-256 is registered, or when the file is missing or has other bytes. The worker logs a warning, and the report gives the reason.

An admin decides which version is active. Where WorkOS signs people in, starting and ending a live trial, switching everyone, rolling back and registering a version take an admin account. Everyone who trains can compare versions and set a waiting one aside. A comparison counts as long as the version it was made with is in use. A live trial takes at least 20 runs and 24 hours before an admin can switch everyone (`ULTRA_CONTROL_TRAINING_MIN_SOAK_RUNS`, `ULTRA_CONTROL_TRAINING_MIN_SOAK_HOURS`).

`ULTRA_RARESPOT_SERVING_RESOLVER` turns this on. Give the control plane and every agent worker the same value: the workers act on it, and the Training page tells reviewers whether promoted versions are in use. It is off unless set, because a trained file stays in the training worker's folder (`ULTRA_TRAINING_WORKDIR_ROOT`) and Ultra has no route that sends it to another host. Turn it on where every host with agent workers has that folder at the same path. Docker Compose runs all services on one host and turns it on. Build the sandbox image from the same release as the worker: an older image keeps to its own weights and its summary has no `weights`.

## Local configuration

The local training image mounts the repository's YOLOv5 runtime and RareSpot checkpoint read-only. Place the checkpoint at `data/models/yolo/RareSpotWeights.pt` (git-ignored) before starting the stack; suggestions fail with "RareSpot weights not found" without it. Local CPU inference can run independently of the GPU service. For fine-tuning, configure `ULTRA_COMPUTE_SERVICE_URL` and `ULTRA_COMPUTE_SERVICE_TOKEN` for Ultra's compute executor and share the training work directory with it. A chat completions URL cannot execute this job.

Use paths under the shared `ULTRA_DATA_DIR` for the following inputs: the control plane checks them before it allows a freeze and the training worker reads them, so both must see the same files at the same paths. Review snapshots are written to `training-review-*` directories under the control plane's upload root and read by the worker from the same shared volume and path, so both services also need the same user ID. Keep this evaluation directory separate from the BisQue training source.

| Setting | Input |
| --- | --- |
| `ULTRA_TRAINING_GOLD_FRAME_SOURCE_DIR` | Independent JPEGs and corresponding `.JPG.xml` annotations |
| `ULTRA_TRAINING_SLICE_ASSIGNMENTS_URI` | JSON object mapping every image stem to `prior_train` or `held_out_test`, including both slices |
| `ULTRA_TRAINING_EXCLUSION_INVENTORY_URI` | Recovered training inventory with the same perceptual hash kernel |
| `ULTRA_TRAINING_EXCLUSION_INVENTORY_SHA256` | Lowercase SHA-256 of those exact inventory bytes |

## Measuring improvement

Freeze the initial checkpoint, survey pool, time budget and random seed before a pilot. Randomly assign reviewers to comparable flights and alternate which queue they use first. Independently annotate and adjudicate the images without showing the reviewers’ decisions or confidence scores. Record elapsed time including corrections, deferrals and the full-image check. Keep incomplete images in the ledger.

For an offline comparison, provide a JSON array in observed review order. Each row has the review frame's `source_sha256`, `width`, `height`, `status` and `annotations`, plus elapsed `seconds` and an independent `audit` array of objects with `class_name` and `box` in the same source pixels. Run from `backend/deepagents_runtime`.

```sh
.venv/bin/python -m ultra_deepagents.training.review_audit ledger.json --seconds 600 --seed 17
```

The replay charges the same measured cost to each frame under the two orders. It reports correctly completed images per budgeted minute, misses, extra boxes, class recall and false positives per empty image. Matching is one-to-one within class at IoU ≥ 0.5. Unfinished work gets no credit. A replay assumes order does not change human performance. Validate that assumption in the timed pilot.

Train each arm from the same checkpoint with the same recipe. Compare recall per class and false positives per empty image on untouched flights. Report per-flight results and uncertainty across flights. Faster clicks or a passing deployment gate alone cannot demonstrate an accuracy gain.
