"""Writes small HDF5 files with h5py for the tests of this package.

Run it in this folder with the Python of backend/deepagents_runtime. Each data set has the checksum of its
numbers in an attribute. It is made from what h5py reads, so a test can tell whether it got the same.
"""

import ctypes
import gzip
import hashlib
import pathlib

import h5py
import numpy as np
from h5py import h5d, h5f, h5p, h5s, h5t

folder = pathlib.Path(__file__).parent
endless = h5s.UNLIMITED
# h5py brings the C library with it, and leaves out one of the settings.
library = ctypes.CDLL(str(next((pathlib.Path(h5py.__file__).parent / ".dylibs").glob("libhdf5.*"))))


def varied(shape, kind="u2"):
    """Numbers that differ from their neighbours, and yet can be packed."""
    numbers = np.arange(np.prod(shape, dtype=int)).reshape(shape)
    return ((numbers * 7 + numbers // 11) % 251).astype(kind)


def create(file, name, shape, chunk, most=None, filters=(), kind="u2", early=False, keeps_edges=False):
    """Creates a data set with settings for which h5py has no words."""
    settings = h5p.create(h5p.DATASET_CREATE)
    settings.set_chunk(chunk)
    settings.set_fill_value(np.array(7, kind))
    if early:
        settings.set_alloc_time(h5d.ALLOC_TIME_EARLY)
    for step in filters:
        {"gzip": lambda: settings.set_deflate(6), "shuffle": settings.set_shuffle, "fletcher32": settings.set_fletcher32}[step]()
    if keeps_edges:  # The pieces at the end of an axis are not packed.
        assert library.H5Pset_chunk_opts(ctypes.c_int64(settings.id), 2) == 0
    made = h5d.create(file.id, name.encode(), h5t.py_create(np.dtype(kind), logical=True), h5s.create_simple(shape, most or shape), settings)
    return h5py.Dataset(made)


def fill(file):
    """Everything that the versions of the format store in different ways."""
    for order, label in (("<", "little"), (">", "big")):
        for kind in ("u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f2", "f4", "f8"):
            file[f"types/{label} {kind}"] = varied((3, 5), order + kind)
    file["types/half"] = np.array([0, -0.0, 1, -1, 65504, 6e-8, -6e-8, 6.1e-5, np.inf, -np.inf, 0.333], "f2")
    file["types/truth"] = np.array([[True, False], [False, True]])
    file["types/words"] = np.array([1, 2, 1], h5py.enum_dtype({"iron": 1, "nickel": 2}, "u2"))
    file["types/one"] = 7

    file.create_dataset("missing/all", (4, 5), "i2", fillvalue=-5)
    file.create_dataset("missing/all without a number", (4, 5), "i2")
    file.create_dataset("missing/pieces", (40, 50), ">f4", chunks=(9, 9), fillvalue=2.5)[20:33, 30:40] = 3
    file.create_dataset("missing/packed pieces", (40, 50), "u2", chunks=(9, 9), fillvalue=77, compression="gzip")[20:33, 30:40] = 3

    small = settings = h5p.create(h5p.DATASET_CREATE)
    settings.set_layout(h5d.COMPACT)
    small = h5d.create(file.id, b"compact", h5t.STD_I32LE, h5s.create_simple((4, 6)), settings)
    small.write(h5s.ALL, h5s.ALL, varied((4, 6), "i4"))

    for name, options in {
        "gzip": {"compression": "gzip"},
        "gzip of shuffled": {"compression": "gzip", "shuffle": True},
        "lzf": {"compression": "lzf"},
        "shuffled": {"shuffle": True},
        "with a checksum": {"fletcher32": True},
        "all": {"shuffle": True, "compression": "lzf", "fletcher32": True},
    }.items():
        for kind in ("u1", ">u2", "f4", "f8"):
            file.create_dataset(f"packed/{name} {kind.strip('>')}", data=varied((5, 13, 11), kind), chunks=(2, 5, 11), **options)
    file.create_dataset("packed/noise", data=np.random.default_rng(1).integers(0, 256, (30, 40), "u1"), chunks=(16, 16), compression="lzf")

    file.create_group("index")
    for label, filters in (("", ()), (" packed", ("shuffle", "gzip"))):
        for name, shape, chunk, more in (
            ("single", (12, 13), (12, 13), {}),
            ("fixed", (20, 31), (7, 9), {}),
            ("fixed with pages", (40, 60), (1, 2), {}),
            ("fixed that may grow", (20, 31), (7, 9), {"most": (40, 50)}),
            ("implicit", (20, 31), (7, 9), {"early": True}),
            ("implicit that may grow", (20, 31), (7, 9), {"early": True, "most": (40, 50)}),
            ("grows along the first axis", (150, 11), (2, 6), {"most": (endless, 11)}),
            ("grows along another axis", (5, 90, 4), (2, 1, 3), {"most": (9, endless, 8)}),
            ("grows along both", (60, 50), (3, 4), {"most": (endless, endless)}),
        ):
            create(file, f"index/{name}{label}", shape, chunk, filters=filters, **more)[...] = varied(shape)
        # Only from here on the list of pieces has pages.
        far = create(file, f"index/grows far{label}", (140_000,), (1,), most=(endless,), filters=filters, kind="u1")
        far[1:3], far[131_100:131_103], far[-1:] = 1, 2, 3
        gaps = create(file, f"index/fixed with gaps{label}", (9_000,), (2,), filters=filters)
        gaps[4_001:4_004] = 5
        for name, most, size in (("smaller", (endless, endless), (13, 9)), ("smaller along one axis", (endless, 30), (13, 30))):
            made = create(file, f"index/made {name}{label}", (30, 30), (7, 7), most=most, filters=filters)
            made[...] = varied((30, 30))
            made.resize(size)
    if file.libver[0] not in ("earliest", "v108"):
        create(file, "index/keeps edges", (20, 31), (7, 9), filters=("gzip",), keeps_edges=True)[...] = varied((20, 31))

    # Groups and links
    for number in range(150):
        file.create_group(f"many/a long name with the number {number:03d}")
    few = file.create_group("ordered", track_order=True)
    for name in ("zinc", "iron", "nickel"):
        few[name] = 1
    lots = file.create_group("many ordered", track_order=True)
    for name in ("zinc", "iron", "nickel", "copper", "lead", "gold", "silver", "tin", "cobalt", "argon", "neon"):
        lots.create_group(name)
    links = file.create_group("links")
    links["the same"] = file["ordered"]
    links["up"] = file["/"]
    links["elsewhere"] = h5py.ExternalLink("other.h5", "/x")
    links["nowhere"] = h5py.SoftLink("/nothing")
    links["round"] = h5py.SoftLink("/links/round")
    links["to a later one"] = h5py.SoftLink("/n später/数")
    file["n später/数"] = 5

    links["x" * 255] = file["index"]
    # Headers of many lengths, one of which is 255 bytes, for which the length has all of its bits set.
    for length in range(1, 60):
        file.create_group(f"z lengths/{length}").attrs["n" * 150] = np.bytes_("t" * length)

    # Attributes
    values = file.create_group("attributes").attrs
    values["number"], values["numbers"], values["big"] = 5, np.arange(6).reshape(2, 3), np.array([1, -2], ">i2")
    values["half"], values["truth"], values["largest"] = np.float16(1.5), True, np.uint64(2**63)
    values["text"], values["bytes"], values["texts"] = "häl lo", np.bytes_("fixed"), ["a", "bcd", ""]
    values["empty"], values["none"], values["long"] = h5py.Empty("f4"), np.zeros(0, "i4"), "x" * 5000
    values["object"], values["pair"] = file["ordered"].ref, np.zeros((), [("a", "i4"), ("b", "f4")])
    values.create("blanks", np.bytes_("ab"), dtype=h5py.string_dtype("ascii", 6))
    many = file.create_group("many attributes").attrs
    for number in range(40):
        many[f"number {number}"] = number
    many["long"] = "y" * 5000
    if file.libver[0] != "earliest":
        many["too long"] = np.zeros(20_000, "i4")


def finish(path):
    """Puts the checksums into a file, and packs it."""
    with h5py.File(path, "a", libver=("earliest", "latest")) as file:
        found = []
        file.visititems(lambda name, item: found.append(item) if isinstance(item, h5py.Dataset) else None)
        for item in found:
            numbers = np.ascontiguousarray(item[()])
            kind = np.dtype("f4") if numbers.dtype.kind == "f" and numbers.dtype.itemsize == 2 else numbers.dtype.newbyteorder("<")
            item.attrs["sha256"] = hashlib.sha256(numbers.astype(kind).tobytes()).hexdigest()
        file.attrs["data sets"] = len(found)
    packed = gzip.compress(path.read_bytes(), 9, mtime=0)
    path.with_suffix(".h5.gz").write_bytes(packed)
    path.unlink()
    print(path.name, len(packed), "bytes", len(found), "data sets")


for name, versions in {"oldest": ("earliest", "v108"), "v108": ("v108", "v108"), "v110": ("v110", "v110"), "latest": ("latest", "latest")}.items():
    with h5py.File(folder / f"{name}.h5", "w", libver=versions) as file:
        fill(file)
    finish(folder / f"{name}.h5")

# Places and lengths of other sizes, behind a block that belongs to somebody else.
for places, lengths in ((4, 4), (8, 4), (2, 8)):
    settings = h5p.create(h5p.FILE_CREATE)
    settings.set_sizes(places, lengths)
    settings.set_userblock(1024)
    path = folder / f"places-{places}-{lengths}.h5"
    with h5py.File(h5f.create(bytes(path), h5f.ACC_TRUNC, settings)) as file:
        file["whole"] = varied((4, 5))
        file.create_dataset("pieces", data=varied((20, 9)), chunks=(3, 4), compression="gzip")
        for number in range(20):
            file.create_group(f"many/{number}")
        file["many"].attrs["text"] = "in a heap"
    finish(path)
