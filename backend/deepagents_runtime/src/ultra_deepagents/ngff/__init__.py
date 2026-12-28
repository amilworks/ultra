"""Native OME-NGFF (OME-Zarr) serving for Ultra.

A standalone, stateless reader+render layer for OME-Zarr multiscale stores, served by
the `ngff-service` microservice (see ``ngff.service`` / ``ultra_deepagents.ngff_service``).
It reads chunks lazily via zarr-python — never the whole array — so a 1 TB store serves
only the chunks a viewport needs at the chosen multiscale level. No libbioimage, no Java.

``metadata`` checks what a store says about itself, ``transforms`` turns indices into positions,
``chunks`` limits what one read may touch, ``reader`` puts them together, and ``render`` draws.
"""

from ultra_deepagents.ngff.metadata import NgffError
from ultra_deepagents.ngff.reader import NgffImage, open_ngff

__all__ = ["NgffError", "NgffImage", "open_ngff"]
