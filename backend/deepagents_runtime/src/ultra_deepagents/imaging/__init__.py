"""Images, volumes and videos: what the image service answers, and what the worker derives.

- ``service`` is the HTTP service behind the image routes of the control plane, ``routes`` has
  the routes and ``web`` what every route needs. Each read goes to a ``pool`` of processes,
  because a decoder does one thing at a time and can crash. Derived pyramids are read from the
  local copies of ``pyramid_cache``.
- ``engine`` decides which reader opens a file: ``native_engine`` (libbioimage), ``bioio_engine``
  (tifffile and bioio, whose files ``bioio_sources`` opens), ``hdf5`` or, for tests,
  ``stub_engine``. ``engine_api`` is what they have in common.
- ``view_facts`` is the description of an image that the viewer gets, whatever reader it is from.
  ``viewerinfo`` takes the facts from the metadata of a file, whose names ``metadata`` knows.
- ``worker`` runs the jobs. ``job`` makes tiled pyramids, ``pyramid_publication`` checks them and
  makes them visible, and ``derivative_manifest`` is what the control plane reads about them.
  ``video_export`` renders videos.
"""
