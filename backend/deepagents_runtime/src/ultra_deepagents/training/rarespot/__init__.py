"""RareSpot (yolov5_rarespot) ModelAdapter — plan sections 4.3-4.4, 5, 6.2, 7.3.

The five hooks and the modules that hold them:

- ``materialize_dataset`` (``frames``, ``tiles``) — BOTH purposes ('sync' and
  'gold_cut'): EXIF step 1a BEFORE tiling, manifest-priority GT-layer selection,
  taxonomy reconcile with gray-fill ignore masking for ``prairie_dog_in_burrow``,
  production tiling (``rarespot.tiling.build_sliding_tiles``), YOLO-txt labels,
  sha256 + pHash identity, standard items.
- ``extra_leakage_checks`` (``splits``) — the manifest-declared
  ``aerial_geospatial_overlap`` defense plus identity exclusion against the
  recovered-train-v0 inventory (sha-verified, kernel-pinned; fail-closed refusals
  raise).
- ``evaluate`` (``evaluate``, ``metrics``) — the two-pass eval kernel SHAPE
  (``yolov5_two_pass/v1``): val.py at conf 0.001 for curve metrics, the production
  detect path at the recipe's confidence for operating-point metrics; pure
  ``assemble_detection_metrics`` emits the detection.v1 blob with the five mandatory
  conventions.
- ``smoke_test`` (``evaluate``) — names/nc assertion + one real detect pass (plan 6.2).
- ``train`` (``finetune``) — the M3 command builder (``build_finetune_command``) +
  BN-freeze patch source; the GPU work itself runs on the compute service.
"""
