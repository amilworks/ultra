# BisQue Ultra Go Control Plane

This service is the new Go run-control spine for BisQue Ultra.

## Run

```bash
make control-run
```

## Test

```bash
make control-test
```

For production-shaped durability checks, run the deterministic soak gate and the live Postgres + NATS gate:

```bash
make control-soak
make control-integration
```

`control-soak` is fast and in-process; it stress-tests concurrent idempotent run creation, thousands of replayable worker events, terminal lifecycle updates, and durable thread messages. `control-integration` expects a local Postgres test database and NATS JetStream endpoint, then verifies worker events published through NATS are ingested into Postgres and replay correctly after the app is restarted, including a 1,200-delta autonomous-run event stream paged back from durable storage, worker terminal events published while the Go ingest process is offline, concurrent idempotent retries producing one durable run plus one JetStream job, completed assistant answers hydrating from durable thread messages after restart, durable worker heartbeat rows for fleet liveness, and run leases blocking duplicate workers across restart while still allowing recovery after lease expiry.

The control plane also runs an enabled-by-default expired-lease recovery loop. Configure it with `ULTRA_CONTROL_RUN_RECOVERY_ENABLED`, `ULTRA_CONTROL_RUN_RECOVERY_INTERVAL_SECONDS`, and `ULTRA_CONTROL_RUN_RECOVERY_BATCH_LIMIT`. The loop only requeues non-terminal runs whose Go-owned worker lease has expired, so a browser refresh or worker crash does not strand an autonomous chat while active workers keep their lease.

The chunks of an upload session lie below `<upload root>/.upload_sessions/<session id>/`, which has to be on the same file system as the rest of the upload root. Completing a file joins its chunks in there, moves the joined file to its place and then deletes the chunks, so the upload root needs room for a file twice only while that file is being completed. Canceling an upload deletes its chunks. If it is a folder that becomes one resource, such as an OME-Zarr, and that was not finalized yet, the files that were completed already go too. A cancel answers before all of that is gone.

A sweep at every start and then every hour deletes the chunks that a crash or a failed removal has left behind, and finishes a cancel that did not get to its end. It takes away only what belongs to sessions that the store calls completed or canceled: paused and unfinished uploads keep their chunks, and so does a folder whose session the store does not know. The chunks of a completed file also stay if that file is missing from the upload root or has another size although nobody has deleted its resource, because they can be the only whole copy. Joined in the order of their names, they give the file back; uploading the file again stores it anew. After each start the log reports unknown folders and such files once, with their number and at most ten names.

Notes rollout is deliberately fail-closed. All three gates default to `false` when absent: `ULTRA_CONTROL_NOTES_REQUIRE_EXPECTED_REVISION` makes browser PATCH require the revision it read, `ULTRA_CONTROL_MODEL_NOTES_READ_ENABLED` enables bounded run-scoped search/read, and `ULTRA_CONTROL_MODEL_NOTES_PROPOSALS_ENABLED` enables proposal review surfaces. Proposal creation and commit additionally require strict revision enforcement even if the proposal flag is accidentally enabled early. Values are read at control-plane startup and only explicit `true`, `1`, `on`, `yes`, or `enabled` turns a gate on.

Both model gates are exposed read-only as `features.model_notes_read` and `features.model_notes_proposals` from `/v1/config/public` and `/v2/config/public`; proposal availability is reported only when strict revision enforcement is active. Creating a new run with `selection_context.note_access` returns `503` while model reads are disabled. A matching idempotent replay of an already-created Notes run remains available during rollback or a kill-switch event and is reconciled against its stored canonical Note revisions instead of rereading mutable or deleted Notes. Notes access is a dedicated private-context run mode and cannot currently be combined with selected files, resources, datasets, knowledge, workflows, or tools. `allow_append_proposal` only lets the model create a browser-review proposal; it is never write authority by itself.

Use this production order: deploy the backend with all gates false (legacy browser PATCH is owner-scoped and still travels through atomic CAS), deploy the revision-aware frontend and refresh or age out old browser bundles, set `ULTRA_CONTROL_NOTES_REQUIRE_EXPECTED_REVISION=true`, load-test owner-scoped search against the production Notes corpus before enabling model reads, and finally enable model proposals. Docker Compose falls back to all three gates being true when those variables are unset for end-to-end local development; values in a local `.env` still override those fallbacks.

The Lens engine draws images in the browser from the stored numbers. `GET /v2/uploads/{file_id}/lens` says what a file means and `GET /v2/uploads/{file_id}/lens/store/{content}/{path}` hands out its bytes, both as laid down in `engine/docs/wire.md`. Coarser levels that a file lacks are computed when they are asked for and kept in memory for a while. Where the engine does not read a file, such as one from a rarer microscope, or refuses it, it shows the pyramid that the platform has made of it. Of a plate of wells it opens one field at a time, and reads nothing of the other wells. Of an HDF5 file it shows the volumes and pictures. If there are none, the previous viewer opens the file, which also shows everything else that is in one. A threshold that is saved with a file, by `PATCH /v2/resources/{file_id}` as `ultra_viewer_calibration_v1`, is checked against the file by the engine if that opens it, and by the image service otherwise. Both viewers read it.

The engine is off by default. `ULTRA_CONTROL_LENS_ENGINE_ENABLED=true` switches it on, and `ULTRA_CONTROL_LENS_ENGINE_FORMATS` (default `ome-zarr,nifti,freesurfer,tiff,png,jpeg,czi,lsm,nd2,lif,ims,hdf5,video,converted`) names the formats it opens, where `converted` stands for the pyramids of the platform. Taking one out sends its files back to the previous viewer, or those of a microscope to their converted copies, and an empty list opens none. Whether a file is a TIFF, a PNG or a JPEG, its first bytes decide and not its name. The log names entries of the list that stand for nothing. A volume that is packed with gzip, such as a `.nii.gz` or a `.mgz`, is unpacked into the derivative cache, so it also needs `ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE`, which is on by default. All these copies together take at most `ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE_MAX_BYTES` bytes, or, if that is not set, a quarter of what would be free on the disk without them. The server removes those that nobody has used for the longest time, once an hour and whenever a new one needs room, but none that was used within the last hour. A new copy leaves 1 GiB free, or is not written. With `ULTRA_CONTROL_RETENTION_GC_ENABLED=true`, which is off by default, the retention job removes the copy together with the upload, 30 days after somebody has deleted it. Small pictures of NIfTI and FreeSurfer files show the slice that the engine opens with, in the proportions of the body, with the side on the left that somebody has chosen in the viewer. Where a NIfTI file is left to the previous viewer, the small picture shows it as it is stored, as there. The address of a small picture changes with the settings, so browsers do not go on showing the old one. Files of the other formats have a small picture as well. The NGFF service draws those of OME-Zarr folders, and of a plate or another folder with several pictures the one with which the engine begins. The control plane draws those of photos (PNG, JPEG, GIF, WebP and BMP), except for very large ones of which the image service has a pyramid. Those of TIFF files and of files from microscopes come from the image service once their pyramid is ready. Until then, or without the service, the control plane draws those that the engine opens, and HDF5 files, in a simpler contrast than the viewer finds.

`GET /v2/resources/{file_id}/download` sends a store, which is a folder, as one ZIP file. It is put together on the way and never written to the disk: the files go in as they are, so its length is known beforehand, the same store always gives the same bytes, and a download that broke off goes on where it was. The checksum of a file stands in front of it, so a file of more than 1 MiB is read once before its first byte is sent. A proxy has to be patient for as long as that takes with the largest file in the store.

With the engine the process needs up to about 2.5 GiB more memory: 384 MiB for the parts that it keeps, 256 MiB to compute and to send, 512 MiB for the decoders of PNG and JPEG, up to 300 MiB for where the samples of TIFF files lie, and what Go's collector leaves until its next round. In the worst case the files of microscopes take as much as TIFF files, and HDF5 files twice as much. That was measured with six people who go through a hundred files, many of them large, as fast as the server answers, and with 24 it was no more. `GOMEMLIMIT` lets the collector begin earlier. With 1600 MiB more than the rest of the process needs, the process stayed within 1.7 GiB more. Six people then opened 4 % fewer files in the same time, and 24 a fifth fewer. Where memory is limited, set the variable to that. Small pictures take from the same 384, 256 and 512 MiB, also while the engine is off.

An upload session takes at most 50,000 files, which `max_files_per_session` says in its answer. Its description is one JSON text of up to 16 MiB. The page allows so many only for OME-Zarr folders, which become one resource each, and 10,000 of all others. The names of what is inside such a folder are the keys of its store, which are never changed. So they may only have letters, digits, `.`, `_` and `-`, and an upload with another one is refused before anything is sent.

`ULTRA_CONTROL_LENS_ENGINE_REPLACES_COPIES=true` makes the platform derive no pyramid from a file that the engine opens itself. That saves a processor after each upload, and up to as much disk space as the file has. Whoever opens such a file in the previous viewer waits until its pyramid is made, which takes seconds or minutes. The setting is off by default. Switch it on when the engine has proved itself and nobody needs to go back in a hurry. It removes no pyramid that exists, and switching it off again needs nothing else: a file without a pyramid gets one as soon as somebody opens it. The small pictures do not need a pyramid either. For a resource whose `thumbnail_interaction` is `frames`, `?frame=` asks for another slice or time point.

## Postgres Integration

```bash
make postgres-init
ULTRA_CONTROL_DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:55432/bisque_ultra_test make control-migrate
cd backend/controlplane
ULTRA_CONTROL_TEST_DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:55432/bisque_ultra_test go test ./internal/store -run TestPostgresStoreThreadRunEventArtifactFlow -count=1
```

Production startup verifies that the Postgres control-plane schema is present before serving. Run `make control-migrate` during deploys before starting `ultra-control`. The schema owns first-class admin users and organizations (`control_users`, `control_organizations`) and worker fleet heartbeats (`control_worker_heartbeats`) so local admin account management and autonomous-worker operations stay aligned with a future WorkOS-backed identity boundary.

## NATS Integration

```bash
docker run --rm -p 4223:4222 nats:2-alpine -js
cd backend/controlplane
ULTRA_CONTROL_TEST_NATS_URL=nats://127.0.0.1:4223 go test ./internal/eventbus -run TestNATSBusPublishesJobAndRunEvent -count=1
```

The NATS integration gate also verifies deterministic `Nats-Msg-Id` retry deduplication for jobs, worker events, and cancellation signals so uncertain publish retries do not enqueue duplicate autonomous work.

## Contract

The public contract lives in `api/openapi.yaml`. Regenerate Go types and sqlc queries with:

```bash
make control-generate
```
