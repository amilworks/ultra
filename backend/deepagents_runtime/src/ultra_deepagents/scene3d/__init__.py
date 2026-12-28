"""The Lens ``scene3d`` derive: 3D Gaussian splats and point maps into streamable chunks.

The wire contract is frozen in ``backend/contracts/scene3d/CONTRACT.md``; this package is
the Python half of it.

- :mod:`~ultra_deepagents.scene3d.ply` — header-driven streaming PLY reader. Every
  property offset is derived from the header, because real writers disagree about the
  record layout (Postshot omits normals: 236 B/splat, not INRIA's 248 B).
- :mod:`~ultra_deepagents.scene3d.colmap` — COLMAP sparse-model reader.
- :mod:`~ultra_deepagents.scene3d.streaming` — bounded-memory measurement of splats, and
  points into density tiers. The partition is exact; nothing is dropped.
- :mod:`~ultra_deepagents.scene3d.chunks` — the ``UPC1`` point chunk.
- :mod:`~ultra_deepagents.scene3d.rad_lod` — Spark's paged level-of-detail tree for splats.
- :mod:`~ultra_deepagents.scene3d.manifest` — the ``ultra.scene3d.v1`` document, including
  the ``limitations`` sentences that state what the viewer is not doing.
- :mod:`~ultra_deepagents.scene3d.poster` — a CPU orthographic thumbnail for the
  Resources grid, explicitly not the WebGL render.
- :mod:`~ultra_deepagents.scene3d.archive` — a scene that arrives as a ZIP file.
- :mod:`~ultra_deepagents.scene3d.reconstruction` — the points, cameras and photos of a COLMAP
  model.
- :mod:`~ultra_deepagents.scene3d.publication` — the folder that the files are published in.
- :mod:`~ultra_deepagents.scene3d.job` — the ``scene.derive`` runner the NATS worker wraps.
"""
