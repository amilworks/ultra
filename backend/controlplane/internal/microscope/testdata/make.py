"""Writes small CZI files with pylibCZIrw, the library of Zeiss, for the tests of this package, and checks the
files of the other makers.

Run it in this folder with the Python of backend/deepagents_runtime. Each sample has a number of its own,
so that a test can tell which one it got: see varied in czi_test.go.
"""

import pathlib

import nd2
import numpy as np
from pylibCZIrw import czi
from readlif.reader import LifFile

folder = pathlib.Path(__file__).parent


def varied(kind, t, c, z, height, width, first=(0, 0), colors=0):
    y, x = np.mgrid[first[0] : first[0] + height, first[1] : first[1] + width].astype(np.uint64)
    numbers = x + 50 * y + 3000 * z + 20000 * c + 90000 * t
    if colors:  # which count as channels. The library wants blue first
        numbers = np.stack([numbers + 20000 * color for color in reversed(range(colors))], axis=-1)
    return (numbers % 251 if kind == np.uint8 else numbers % 65521).astype(kind)


def write(name, packing=None, **metadata):
    path = folder / (name + ".czi")
    path.unlink(missing_ok=True)
    return czi.create_czi(str(path), compression_options=packing)


# Tiles that lie on top of each other, the first one at a place below zero, in two planes of each axis.
with write("tiles") as file:
    for t in range(2):
        for c in range(2):
            for z in range(2):
                for y, x in ((0, 0), (0, 14), (9, 0), (9, 14)):
                    file.write(varied(np.uint16, t, c, z, 12, 20, (y, x)), location=(x - 5, y - 7), plane={"T": t, "C": c, "Z": z})
    file.write_metadata("tiles", {0: "DAPI", 1: "GFP"}, scale_x=0.25e-6, scale_y=0.5e-6, scale_z=2e-6)

for name, packing, kind in (
    ("zstd-u1", "zstd0:ExplicitLevel=3", np.uint8),
    ("zstd-header-f4", "zstd1:ExplicitLevel=3", np.float32),
    ("zstd-split-u2", "zstd1:ExplicitLevel=3;PreProcess=HiLoByteUnpack", np.uint16),
):
    with write(name, packing) as file:
        for z in range(3):
            file.write(varied(kind, 0, 0, z, 30, 40), plane={"Z": z})

for name, packing, kind in (("colors-u1", None, np.uint8), ("colors-u2-zstd", "zstd1:PreProcess=HiLoByteUnpack", np.uint16)):
    with write(name, packing) as file:
        file.write(varied(kind, 0, 0, 0, 11, 13, colors=3))

# Scenes far from each other, of different sizes. The numbers of the second are those of the time point 1.
with write("scenes") as file:
    file.write(varied(np.uint8, 0, 0, 0, 7, 9), location=(1000, 2000), scene=0)
    file.write(varied(np.uint8, 1, 0, 0, 5, 6), location=(-300, 40), scene=1)

# The other files were written by fixtures_test.go. The readers of these formats find the same in them.
with czi.open_czi(str(folder / "levels.czi")) as file:
    for t, zoom in ((0, 1.0), (1, 0.5)):
        height, width = int(20 * zoom), int(40 * zoom)
        assert np.array_equal(file.read(zoom=zoom)[..., 0], varied(np.uint8, t, 0, 0, height, width)), "pylibCZIrw reads other samples"

with nd2.ND2File(folder / "positions.nd2") as file:
    planes = [[[varied(np.uint16, position, c, z, 5, 7) for c in range(2)] for z in range(3)] for position in range(2)]
    assert dict(file.sizes) == {"P": 2, "Z": 3, "C": 2, "Y": 5, "X": 7}
    assert np.array_equal(file.asarray(), np.array(planes)), "nd2 reads other samples"
    assert [point.name for point in file.experiment[0].parameters.points] == ["A1", "B2"]
    assert [channel.channel.name for channel in file.metadata.channels] == ["DAPI", "GFP"]
    assert tuple(file.voxel_size()) == (0.65, 0.65, 1.5)

scan, waves = LifFile(folder / "pictures.lif").get_iter_image()
for c in range(2):
    for z in range(2):
        assert np.array_equal(np.asarray(scan.get_frame(z=z, c=c)), varied(np.uint8, 0, c, z, 5, 7)), "readlif reads other samples"
for c in range(4):
    assert np.array_equal(np.asarray(waves.get_plane(requested_dims={5: c})), varied(np.uint8, 1, c, 0, 5, 7)), "readlif reads other samples"
