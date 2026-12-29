"""Writes small HDF5 files with h5py for the tests of this package.

Run it in this folder with the Python of backend/deepagents_runtime. An array that is a picture says in the
attribute "shown" what the package should find: how many samples there are along t, c, z, y and x, their
checksum in this order, and everything that is not usual about it. All other arrays are no pictures. If a
picture has many arrays, the group that stands for it says that.
"""

import gzip
import hashlib
import json
import pathlib

import h5py
import numpy as np

folder = pathlib.Path(__file__).parent
random = np.random.default_rng(1)


def described(samples):
    samples = np.ascontiguousarray(samples)
    if samples.dtype == bool:
        samples = samples.astype("i1")
    kind = np.dtype("f4") if samples.dtype == np.float16 else samples.dtype.newbyteorder("<")
    size = (1,) * (5 - samples.ndim) + samples.shape
    return {"Size": size, "Number": kind.name, "Digest": hashlib.sha256(samples.astype(kind).tobytes()).hexdigest()}


def show(item, samples, **facts):
    item.attrs["shown"] = json.dumps({**described(samples), **facts})


def varied(shape, kind="f4"):
    """Numbers that nobody takes for labels."""
    return (np.arange(np.prod(shape, dtype=int)).reshape(shape) * 7 % 251).astype(kind)


def channels_first(array):
    return np.moveaxis(array, -1, 0)


def file(name, latest="v108"):
    return h5py.File(folder / f"{name}.h5", "w", libver=("earliest", latest))


def geometry(group, size, spacing=(1, 1, 1)):
    grid = group.create_group("_SIMPL_GEOMETRY")
    grid["DIMENSIONS"], grid["SPACING"], grid["ORIGIN"] = np.array(size, "i8"), np.array(spacing, "f4"), np.zeros(3, "f4")


# DREAM.3D: the largest grid has no arrays, the smallest one is something that was cut out.
with file("cells") as f:
    f.attrs["FileVersion"], f.attrs["first"] = "7.0", "/DataContainers/Volume/CellData/IPFColor"
    f["outside"] = varied((90, 100, 110), "u1")
    geometry(f.create_group("DataContainers/Statistics"), (128, 128, 128))
    small = f.create_group("DataContainers/Small")
    geometry(small, (4, 3, 2))
    small["CellData/FeatureIds"] = varied((2, 3, 4, 1), "i4")
    volume = f.create_group("DataContainers/Volume")
    geometry(volume, (7, 6, 5), (0.5, 0.25, 2))
    volume["CellFeatureData/EquivalentDiameters"] = varied((70, 80))
    cells, steps = volume.create_group("CellData"), {"Step": (0.5, 0.25, 2)}
    for name, components, kind, facts in (
        ("ConfidenceIndex", 1, "f4", {}),
        ("EulerAngles", 3, "f4", {"Channels": ["phi1", "Phi", "phi2"]}),
        ("FeatureIds", 1, "i4", {"IsLabels": True}),
        ("IPFColor", 3, "u1", {"IsColor": True}),
        ("Phases", 1, "f8", {}),
        ("Quats", 4, "f4", {"Channels": ["q0", "q1", "q2", "q3"]}),
        ("Tensor", 6, "f4", {}),
    ):
        cells[name] = varied((5, 6, 7, components), kind)
        show(cells[name], channels_first(cells[name][()]), **facts, **steps)
    cells["Without components"] = varied((5, 6, 7), "u2")
    show(cells["Without components"], cells["Without components"][()], **steps)
    cells["One after the other"], cells["Of another grid"] = varied((210, 1)), varied((7, 6, 5, 1))
    cells["A matrix for each"] = varied((5, 6, 7, 3, 3))

# A single plane, whose distances make no sense. The group has the name that other versions give it.
with file("plane") as f:
    f.attrs["first"] = "/DataStructure/Scan/Cell Data/GrainIds"
    scan = f.create_group("DataStructure/Scan")
    geometry(scan, (7, 6, 1), (0, 1, 1))
    scan["Cell Data/A first one"], scan["Cell Data/GrainIds"] = varied((1, 6, 7, 1)), varied((1, 6, 7, 1), "i4")
    show(scan["Cell Data/A first one"], scan["Cell Data/A first one"][..., 0])
    show(scan["Cell Data/GrainIds"], scan["Cell Data/GrainIds"][..., 0], IsLabels=True)
    line = f.create_group("DataStructure/Line")
    geometry(line, (500, 1, 1))
    line["CellData/FeatureIds"] = varied((1, 1, 500, 1), "i4")

with file("arrays") as f:
    f.attrs["first"] = "/scan/volume"
    scan = f.create_group("scan")
    scan.create_dataset("volume", data=varied((12, 60, 62)), chunks=(5, 8, 9), compression="gzip")
    show(scan["volume"], scan["volume"][()], Block={"Channels": 1, "Depth": 5, "Height": 8, "Width": 9, "Bytes": 1440})
    blocks = np.kron(random.permutation(48).reshape(3, 4, 4), np.ones((1, 16, 16))).astype("i4") * 1000
    scan["regions"], scan["counts"] = blocks, random.poisson(0.2, (3, 64, 64)).astype("u2")
    show(scan["regions"], blocks, IsLabels=True)
    show(scan["counts"], scan["counts"][()])
    for name, kind, facts in (
        ("a mask", "u1", {"IsLabels": True}),
        ("truth", "?", {"IsLabels": True}),
        ("scan of ideas", "u1", {}),
        ("big", ">u2", {}),
        ("Labels with a point", "f4", {}),
    ):
        scan[name] = varied((9, 10, 12), kind)
        show(scan[name], scan[name][()], **facts)
    for name, value, unit in (
        ("density", "HU", "HU"),
        ("density in a list", ["g/cm³"], "g/cm³"),
        ("density without end", "x" * 200, ""),
        ("density with a control character", "a\nb", ""),
    ):
        scan[name] = varied((9, 10, 12), "i2")
        scan[name].attrs["Unit-Name"] = value
        show(scan[name], scan[name][()], **({"Unit": unit} if unit else {}))
    photos = f.create_group("photos")
    for name, shape, kind, facts in (
        ("in colour", (20, 30, 3), "u1", {"IsColor": True}),
        ("of 16 bits", (20, 30, 3), "u2", {"IsColor": True}),
        ("see through", (20, 30, 4), "u1", {"IsColor": True, "LeavesOutOpacity": True}),
        ("a flow", (20, 30, 3), "f4", {}),
        ("in a stack", (5, 20, 30, 3), "u1", {"IsColor": True}),
        ("with two channels", (5, 20, 30, 2), "i2", {}),
        ("packed", (20, 30, 3), "u1", {"IsColor": True, "Block": {"Channels": 3, "Depth": 1, "Height": 7, "Width": 8, "Bytes": 168}}),
    ):
        photos.create_dataset(name, data=varied(shape, kind), **({"chunks": (7, 8, 3), "compression": "lzf"} if name == "packed" else {}))
        samples = channels_first(photos[name][()])
        show(photos[name], samples[:3] if facts.get("LeavesOutOpacity") else samples if samples.ndim == 4 else samples[:, None], **facts)
        if samples.ndim == 3 and not facts.get("LeavesOutOpacity"):
            show(photos[name], samples[:, None], **facts)
        elif samples.ndim == 3:
            show(photos[name], samples[:3, None], **facts)
    f["matrix"], f["half"] = varied((64, 500)), varied((64, 64), "f2")
    show(f["matrix"], f["matrix"][()])
    show(f["half"], f["half"][()])

    tables = f.create_group("tables")
    for name, shape in {
        "with few columns": (5000, 63), "far too long": (64, 520), "of vectors": (500, 3), "a curve": (5000,), "of thin planes": (90, 7, 90),
        "of thin rows": (90, 90, 7), "with a last axis that nobody knows": (5, 20, 30, 5), "with five axes": (2, 2, 20, 30, 3),
        "of small pictures": (50, 6, 7, 3),
    }.items():
        tables[name] = varied(shape)
    tables["empty"], tables["words"] = np.zeros((0, 90, 90)), np.full((70, 70), b"word")
    tables["pairs"] = np.zeros((70, 70), [("a", "i4"), ("b", "f4")])

# The marks of "HDF5 Image and Palette"
with file("marks") as f:
    f.attrs["first"] = "/planes"
    for name, shape, interlace, order in (
        ("pixels", (20, 30, 3), "INTERLACE_PIXEL", (2, 0, 1)),
        ("lines", (20, 3, 30), "INTERLACE_LINE", (1, 0, 2)),
        ("planes", (3, 40, 30), "INTERLACE_PLANE", (0, 1, 2)),
    ):
        f[name] = varied(shape, "u1")
        f[name].attrs["CLASS"], f[name].attrs["IMAGE_SUBCLASS"] = np.bytes_("IMAGE"), np.bytes_("IMAGE_TRUECOLOR")
        f[name].attrs["INTERLACE_MODE"] = np.bytes_(interlace)
        show(f[name], np.transpose(f[name][()], order)[:, None], IsColor=True)
    f["colours/all"], f["colours/few"] = random.integers(0, 256, (256, 3), "u1"), np.array([[255, 0, 0], [0, 255, 0]], "u1")
    f["colours/of another kind"] = np.zeros((256, 4), "u1")
    for name, palette in (("indexed", "all"), ("with few colours", "few"), ("with other colours", "of another kind")):
        f[name] = varied((4, 5), "u1") % 40
        f[name].attrs["CLASS"], f[name].attrs["IMAGE_SUBCLASS"] = np.bytes_("IMAGE"), np.bytes_("IMAGE_INDEXED")
        f[name].attrs["PALETTE"] = f["colours"][palette].ref
        if name == "with other colours":
            show(f[name], f[name][()])
            continue
        colours = np.zeros((256, 3), "u1")
        colours[: len(f["colours"][palette])] = f["colours"][palette][()]
        show(f[name], channels_first(colours[f[name][()]])[:, None], IsColor=True)
    for name, origin, facts in (("grey", None, {}), ("with its corner", "UL", {}), ("mirrored", "LL", {"IsTurned": True})):
        f[name] = varied((4, 5), "u1")  # so small that it needs the mark
        f[name].attrs["CLASS"] = np.bytes_("IMAGE")
        if origin:
            f[name].attrs["DISPLAY_ORIGIN"] = np.bytes_(origin)
        show(f[name], f[name][()], **facts)

# A volume with labels that is large enough for coarser levels, in packed pieces with several planes
with file("stack") as f:
    f.attrs["first"] = "/labels"
    z, y, x = np.indices((40, 150, 170))
    regions = ((z // 9 + y // 21 * 5 + x // 34 * 50) % 7 * 300).astype("u2")
    f.create_dataset("labels", data=regions, chunks=(16, 32, 32), compression="gzip", compression_opts=9, shuffle=True)
    show(f["labels"], regions, IsLabels=True, Block={"Channels": 1, "Depth": 16, "Height": 32, "Width": 32, "Bytes": 32768})

# Numbers that are somewhere else
with file("elsewhere", "v110") as f:
    f.attrs["first"], f.attrs["is incomplete"] = "/here", True
    f["here"] = varied((80, 80))
    show(f["here"], f["here"][()])
    f.create_dataset("in another file", (70, 70), "u2", external=[("numbers.raw", 0, 9800)])
    joined = h5py.VirtualLayout((70, 70), "u2")
    joined[...] = h5py.VirtualSource(f["here"])[:70, :70]
    f.create_virtual_dataset("in another array", joined)

# More than anybody goes through, so there could be pictures that are not found
with file("many") as f:
    f.attrs["first"], f.attrs["is incomplete"] = "/a plane", True
    f["a plane"] = varied((64, 64))
    show(f["a plane"], f["a plane"][()])
    for number in range(513):
        f.create_group(f"others/{number}")

# Axes with names, as ilastik, vigra and the library itself write them
def tags(item, axes, steps={}, units=None):
    item.attrs["axistags"] = json.dumps({"axes": [
        {"key": axis, "typeFlags": 2, "resolution": steps.get(axis, 0.0), "description": ""} for axis in axes]})
    if units is not None:
        item.attrs["axis_units"] = json.dumps(units)


with file("axes") as f:
    f.attrs["first"] = "/over time"
    for name, axes, shape, kind, facts in (
        ("over time", "tczyx", (3, 2, 6, 30, 32), "u2", {}),
        ("in another order", "xyzct", (12, 11, 5, 2, 3), "u2", {}),
        ("so small", "yx", (3, 4), "f4", {}),
        ("chances", "zyxc", (2, 9, 10, 6), "f4", {}),
        ("three classes", "yxc", (9, 10, 3), "f4", {}),
        ("three dyes", "cyx", (3, 9, 10), "u2", {}),
        ("a photo", "yxc", (9, 10, 3), "u1", {"IsColor": True}),
        ("with opacity", "yxc", (9, 10, 4), "u1", {}),
        ("a plane with a time", "tyx", (1, 9, 10), "u1", {}),
        ("objects", "yx", (9, 10), "u1", {"IsLabels": True}),
        ("one object", "yx", (9, 10), "u1", {"IsLabels": True}),
    ):
        f[name] = varied(shape, kind)
        tags(f[name], axes)
        if facts.get("IsLabels"):
            f[name].attrs["display_mode"] = "random-colortable" if name == "objects" else "binary-mask"
        samples, order = f[name][()], [axes.index(axis) for axis in "tczyx" if axis in axes]
        samples = np.transpose(samples, order)
        for at, axis in enumerate("tczyx"):
            if axis not in axes:
                samples = np.expand_dims(samples, at)
        show(f[name], samples, **facts)
    um = ["micrometer"] * 3
    for name, steps, units, facts in (
        ("in micrometres", {"z": 2, "y": 0.5, "x": 0.25}, {"z": "um", "y": "um", "x": "µm"}, {"Step": (0.25, 0.5, 2), "Units": um}),
        ("partly", {"z": 2, "y": 0.5, "x": 0}, {"z": "nm", "y": "furlong"}, {"Step": (0, 0, 2), "Units": ["", "", "nanometer"]}),
        ("without a unit", {"z": 4, "y": 1, "x": 1}, None, {"Step": (1, 1, 4)}),
        ("all alike", {"z": 1, "y": 1, "x": 1}, {}, {}),
    ):
        f[name] = varied((9, 10, 12), "u1")
        tags(f[name], "zyx", steps, units)
        show(f[name], f[name][()], **facts)
    f["film"] = varied((4, 9, 10), "u1")
    tags(f["film"], "tyx", {"t": 1.5}, {"t": "min"})
    show(f["film"], f["film"][()][:, None, None], Interval={"Step": 1.5, "Unit": "minute"})
    # What makes no sense counts as if it were not there.
    for name, text in (
        ("an axis without a name", '{"axes": [{"key": "?"}, {"key": "y"}, {"key": "x"}]}'), ("two axes with one name", '{"axes": [{"key": "y"}, {"key": "y"}, {"key": "x"}]}'),
        ("no plane", '{"axes": [{"key": "t"}, {"key": "z"}, {"key": "x"}]}'), ("too few axes", '{"axes": [{"key": "y"}, {"key": "x"}]}'),
        ("too many axes", '{"axes": [{"key": "c"}, {"key": "z"}, {"key": "y"}, {"key": "x"}]}'),
        ("something else", '["axes"]'), ("no JSON", "{axes"),
    ):
        f[name] = varied((9, 10, 12), "u1")
        f[name].attrs["axistags"] = text
        show(f[name], f[name][()])
    f["by the library"], f["not all of them"] = varied((3, 9, 10), "u1"), varied((9, 10, 12), "u1")
    f["with its channels"] = varied((5, 9, 10), "u1")
    for axis, label in enumerate(("Time", "y", "X")):
        f["by the library"].dims[axis].label = label
        f["with its channels"].dims[axis].label = label if axis else "channels"
        if axis:
            f["not all of them"].dims[axis].label = label
    show(f["by the library"], f["by the library"][()][:, None, None])
    show(f["with its channels"], f["with its channels"][()][:, None])
    show(f["not all of them"], f["not all of them"][()])
    for name, steps, facts in (
        ("for Fiji", (2, 0.5, 0.25), {"Step": (0.25, 0.5, 2), "Units": um}), ("for Fiji without a depth", (0, 0.5, 0.25), {"Step": (0.25, 0.5, 0), "Units": ["micrometer", "micrometer", ""]}),
        ("with two sizes", (0.5, 0.25), {}), ("with a size that is none", ("a", "b", "c"), {}),
    ):
        f[name] = varied((9, 10, 12), "u1")
        f[name].attrs["element_size_um"] = np.array(steps) if steps[0] != "a" else list(steps)
        show(f[name], f[name][()], **facts)
    f["with two names"] = varied((9, 10, 12), "u1")
    f["with two names"].attrs["DIMENSION_LABELS"] = ["y", "x"]
    show(f["with two names"], f["with two names"][()])
    f["for Fiji and ilastik"] = varied((9, 10, 12), "u1")
    f["for Fiji and ilastik"].attrs["element_size_um"] = np.array((2, 0.5, 0.25))
    tags(f["for Fiji and ilastik"], "zyx", {"z": 9, "y": 8, "x": 7}, {"z": "nm", "y": "nm", "x": "nm"})
    show(f["for Fiji and ilastik"], f["for Fiji and ilastik"][()], Step=(0.25, 0.5, 2), Units=um)

# Maps of diffraction cameras, which are lists
with file("maps") as f:
    f.attrs["first"] = "/one/EBSD/Data/IQ"
    f["a photo"] = varied((90, 100), "u1")
    show(f["a photo"], f["a photo"][()])
    for scan, names, rows, columns in (
        ("one", ("nColumns", "nRows", "Step X", "Step Y"), 9, 12), ("two", ("X Cells", "Y Cells", "X Step", "Y Step"), 11, 8),
        ("of six corners", ("nColumns", "nRows", "Step X", "Step Y"), 9, 12), ("a line", ("nColumns", "nRows", "Step X", "Step Y"), 1, 200),
        ("without a size", ("a", "b", "c", "d"), 9, 12),
    ):
        header, data = f.create_group(f"{scan}/EBSD/Header"), f.create_group(f"{scan}/EBSD/Data")
        for name, value in zip(names, (columns, rows, 0.5, 0.25)):
            header[name] = np.array([value], ">i4" if value >= 1 else ">f4")
        header["Notes"], header["Many"] = "nothing", np.arange(5)
        count = rows * columns - (rows // 2 if scan == "of six corners" else 0)
        for name, components, kind, facts in (
            ("CI", 1, "f4", {}), ("Euler", 3, "f4", {"Channels": ["phi1", "Phi", "phi2"]}), ("IQ", 1, ">f4", {}),
            ("Phase", 1, "i1", {"IsLabels": True}), ("Two", 2, "u2", {}), ("Valid", 1, "?", {"IsLabels": True}), ("Grains", 1, "i4", {}),
        ):
            packed = {"chunks": (min(3 * columns, count), components)[: 1 + (components > 1)], "compression": "gzip"} if name in ("CI", "Euler", "Grains") else {}
            data.create_dataset(name, data=varied((count, components) if components > 1 else (count,), kind), **packed)
            if packed:
                bytes_each = 3 * columns * components * 4
                facts = {**facts, "Block": {"Channels": components, "Depth": 1, "Height": 3, "Width": columns, "Bytes": bytes_each}}
            if scan in ("one", "two"):
                samples = np.moveaxis(data[name][()].reshape(rows, columns, components), -1, 0)[:, None]
                show(data[name], samples, Step=(0.5, 0.25, 0), Units=["micrometer", "micrometer", ""], **facts)
        data["Of another length"], data["Words"], data["Patterns"] = varied((count + 1,)), np.full(count, b"word"), varied((count, 5, 5), "u1")


def halved(samples, *axes):
    """Averages of two samples, without the last one if there is no other."""
    for axis in axes:
        pairs = samples.shape[axis] // 2
        samples = (np.take(samples, range(0, 2 * pairs, 2), axis) + np.take(samples, range(1, 2 * pairs, 2), axis) * 1.0) / 2
    return samples


def level(samples, scale, block):
    return {**described(samples), "Scale": scale, "Block": dict(zip(("Channels", "Depth", "Height", "Width", "Bytes"), block))}


# BigDataViewer: numbers without a sign that are written as if they had one, and a view that ends early, whose
# numbers do have one. The file has only some of the time points, and further views have longer names
with file("views") as f:
    f.attrs["first"], f.attrs["is incomplete"] = "/s00", True
    for view, times in (("s00", 3), ("s100", 1)):
        kind = "u2" if view == "s00" else "i2"
        largest = random.integers(0, 65536, (times, 6, 40, 50), "u2").astype(kind)
        levels = [largest, halved(largest, 2, 3).astype(kind), halved(largest, 1, 2, 3, 2, 3).astype(kind)]
        f[f"{view}/resolutions"] = np.array([[1, 1, 1], [2, 2, 1], [4, 4, 2]], "f8")
        f[f"{view}/subdivisions"] = np.array([[16, 16, 4]] * 3, "i4")
        if view == "s100":
            f[view].attrs["dataType"] = np.bytes_("int16")
        for number, samples in enumerate(levels):
            for t, name in enumerate(("t00018", "t00019", "t00021")):
                f.require_group(name)
                if t < times:
                    shape = tuple(min(a, b) for a, b in zip((4, 16, 16), samples.shape[1:]))
                    f.create_dataset(f"{name}/{view}/{number}/cells", data=samples[t].astype("i2"), chunks=shape, compression="gzip")
        whole = [np.concatenate([samples, np.zeros((3 - times, *samples.shape[1:]), kind)])[:, None] for samples in levels]
        finest, *coarser = (level(*facts) for facts in zip(whole, ((1, 1, 1), (2, 2, 1), (4, 4, 2)), (
            (1, 4, 16, 16, 2048), (1, 4, 16, 16, 2048), (1, 3, 10, 12, 720))))
        show(f[view], whole[0], Block=finest["Block"], Coarser=coarser)
    f["s02/resolutions"] = np.ones((1, 3))  # of which there are no samples


def characters(item, **texts):
    """Imaris writes each letter as an element of its own."""
    for name, text in texts.items():
        item.attrs[name] = np.frombuffer(text.encode("latin-1") or b"\0", "S1")


# Imaris: arrays that are larger than the image, a channel without samples, and one that says nothing
with file("imaris") as f:
    f.attrs["first"] = "/DataSet"
    characters(f, ImarisDataSet="ImarisDataSet", ImarisVersion="5.5.0", DataSetDirectoryName="DataSet",
               DataSetInfoDirectoryName="DataSetInfo", ThumbnailDirectoryName="Thumbnail")
    f.attrs["NumberOfDataSets"] = np.array([1], "u4")
    largest = random.integers(0, 4096, (2, 4, 7, 45, 50), "u2")
    largest[:, 2], largest[1, 1] = 0, 0
    levels = [largest, halved(largest, 3, 4).astype("u2"), halved(largest, 2, 3, 4, 3, 4).astype("u2")]
    pieces = ((4, 16, 32), (4, 16, 16), (3, 11, 12))
    for number, (samples, piece) in enumerate(zip(levels, pieces)):
        for t in range(2):
            for c in range(4):
                channel = f.create_group(f"DataSet/ResolutionLevel {number}/TimePoint {t}/Channel {c}")
                size = samples.shape[2:]
                characters(channel, **{f"ImageSize{axis}": str(length) for axis, length in zip("ZYX", size)})
                if c == 2 or (t, c) == (1, 1):
                    continue
                room = [-(-length // part) * part for length, part in zip(size, piece)]
                array = np.pad(samples[t, c], [(0, a - b) for a, b in zip(room, size)], constant_values=9)
                channel.create_dataset("Data", data=array, chunks=piece, compression="gzip", shuffle=True)
                channel["Histogram"] = np.zeros(256, "u8")
    about = f.create_group("DataSetInfo")
    characters(about.create_group("Image"), X="50", Y="45", Z="7", Unit="um", ExtMin0="-10", ExtMin1="0", ExtMin2="3.5",
               ExtMax0="15", ExtMax1="22.500", ExtMax2="17.5", Name="(name not specified)", Description="")
    characters(about.create_group("TimeInfo"), DatasetTimePoints="2", FileTimePoints="2",
               TimePoint1="2020-01-31 23:59:58.000", TimePoint2="2020-02-01 00:00:03.500")
    for c, facts in enumerate((
        {"Name": "DAPI", "Color": "0.000 0.000 1.000", "ColorMode": "BaseColor", "ColorRange": "100.000 2000.500"},
        {"Name": "(name not specified)", "Color": "1 0.5 0", "ColorMode": "BaseColor", "ColorRange": "0.000 65535.000"},
        {"Name": "Gr\xfcn", "ColorMode": "TableColor", "Color": "1 1 1", "ColorRange": "7 7"},
        {"Name": "", "Color": "green"},
    )):
        characters(about.create_group(f"Channel {c}"), **facts)
    about["Log/Entries"] = np.zeros(3)
    finest, *coarser = (level(samples, scale, (1, *piece, 2 * int(np.prod(piece))))
                        for samples, scale, piece in zip(levels, ((1, 1, 1), (2, 2, 1), (4, 4, 2)), pieces))
    show(f["DataSet"], largest, Step=(0.5, 0.5, 2), Units=um, Interval={"Step": 5.5, "Unit": "second"},
         Channels=["DAPI", "", "Gr\xfcn", ""], Colors=["#0000ff", "#ff8000", "", ""], Ranges=[[100, 2000.5], [0, 0], [0, 0], [0, 0]],
         Block=finest["Block"], Coarser=coarser)

# Recordings that are not as they should be: without samples, or with arrays that do not fit together
with file("no-samples") as f:
    characters(f, ImarisDataSet="ImarisDataSet")
    f.create_group("DataSet/ResolutionLevel 0/TimePoint 0/Channel 0")
with file("several-kinds") as f:
    characters(f, ImarisDataSet="ImarisDataSet")
    f["DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data"] = varied((2, 9, 10), "u1")
    f["DataSet/ResolutionLevel 0/TimePoint 0/Channel 1/Data"] = varied((2, 9, 10), "u2")
with file("changes") as f:
    characters(f, ImarisDataSet="ImarisDataSet")
    for t, (shape, kind) in enumerate((((2, 9, 10), "u1"), ((3, 9, 10), "u1"), ((2, 8, 10), "u1"), ((2, 9, 10), "i1"), ((9, 10), "u1"))):
        f[f"DataSet/ResolutionLevel 0/TimePoint {t}/Channel 0/Data"] = varied(shape, kind)
with file("many-channels") as f:
    characters(f, ImarisDataSet="ImarisDataSet")
    channels = f.create_group("DataSet/ResolutionLevel 0/TimePoint 0")
    channels["Channel 0/Data"] = varied((2, 9, 10), "u1")
    for c in range(1, 1025):
        channels[f"Channel {c}"] = channels["Channel 0"]

# One that still can be shown: with names that do not count, no samples in the first channel, arrays that are
# smaller than the file says, distances without a unit, and another image
with file("gaps") as f:
    f.attrs["first"], f.attrs["is incomplete"] = "/DataSet", True
    characters(f, ImarisDataSet="ImarisDataSet")
    f.attrs["NumberOfDataSets"] = np.array([2], "u4")
    shown = np.zeros((11, 2, 2, 9, 10), "u1")
    for t, name in enumerate((*range(11), "011", 12)):
        for c in (0, 1, 3):
            channel = f.create_group(f"DataSet/ResolutionLevel 0/TimePoint {name}/Channel {c}")
            if c == 1:
                characters(channel, ImageSizeX="500", ImageSizeY="9", ImageSizeZ="many")
                channel["Data"] = varied((2, 9, 10), "u1") // 2 + np.uint8(t)
                shown[t % 11, 1] = channel["Data"][()] if t < 11 else shown[t % 11, 1]
    characters(f.create_group("DataSetInfo/Image"), ExtMin0="0", ExtMin1="0", ExtMin2="0", ExtMax0="5", ExtMax1="4.5", ExtMax2="4")
    show(f["DataSet"], shown, Step=(0.5, 0.5, 2), Units=um)

# Views whose second level is none: its numbers have another type, it is larger, or its scale makes no sense
with file("other-levels") as f:
    f.attrs["first"] = "/s00"
    for view, (scale, shape, kind) in enumerate((
        ((2, 2, 1), (4, 10, 15), "u1"), ((2, 2, 1), (5, 10, 15), "u2"), ((0.5, 2, 1), (4, 10, 15), "u2"),
        ((np.nan, 2, 1), (4, 10, 15), "u2"), ((np.inf, 2, 1), (4, 10, 15), "u2"), ((1, 1, 1), (4, 20, 30), "u2"),
        ((2, 1e300, 1), (4, 10, 15), "u2"),
    )):
        f[f"s{view:02d}/resolutions"] = np.array([(1, 1, 1), scale], "f8")
        f[f"t00000/s{view:02d}/0/cells"], f[f"t00000/s{view:02d}/1/cells"] = varied((4, 20, 30), "u2"), varied(shape, kind)
        show(f[f"s{view:02d}"], varied((4, 20, 30), "u2"))
with file("many-views") as f:
    f["s00/resolutions"], f["t00000/s00/0/cells"] = np.ones((1, 3), "u1"), np.zeros((1, 1, 1), "u1")
    for view in range(1, 513):
        f[f"s{view:02d}"], f[f"t00000/s{view:02d}"] = f["s00"], f["t00000/s00"]

with file("only-names") as f:
    f.attrs["first"] = "/a photo"
    f["s00/resolutions"], f["a photo"] = np.ones((1, 3)), varied((90, 100), "u1")
    f.create_group("t00000/s00/0")
    show(f["a photo"], f["a photo"][()])

with file("tables") as f:
    f["losses"], f["weights"], f["name"] = varied((900,)), varied((128, 10)), "a model"

for path in sorted(folder.glob("*.h5")):
    packed = gzip.compress(path.read_bytes(), 9, mtime=0)
    path.with_suffix(".h5.gz").write_bytes(packed)
    path.unlink()
    print(path.name, len(packed), "bytes")
