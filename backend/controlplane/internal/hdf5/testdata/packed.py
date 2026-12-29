"""Writes packed.h5, whose arrays are packed in ways that h5py does not know.

Run it in this folder with the Python of backend/deepagents_runtime and the package imagecodecs 2026.3.6. The
pieces are packed by the libraries that other programs use, too: c-blosc, LZ4, bitshuffle, libaec and
Zstandard. The checksum in the attributes is made from the numbers before that. As h5py cannot read them,
each piece is unpacked again here, by the same libraries.
"""

import gzip
import hashlib
import itertools
import math
import pathlib

import h5py
import imagecodecs
import numpy as np
from h5py import h5d, h5p, h5s, h5t, h5z

folder = pathlib.Path(__file__).parent
random = np.random.default_rng(7)


def smooth(shape, kind):
    """Neighbours are alike, there is some noise, and a part is empty."""
    axes = np.meshgrid(*(np.linspace(0, 3, length) for length in shape), indexing="ij")
    waves = sum(np.sin(axis * (2 + i)) for i, axis in enumerate(axes)) + random.normal(0, 0.01, shape)
    waves[: shape[0] // 3] = 0
    most = {"u": 200, "i": 100, "f": 1}[np.dtype(kind).kind] * (1 if np.dtype(kind).itemsize == 1 else 7)
    return (waves * most / 6 + (most / 2 if np.dtype(kind).kind == "u" else 0)).astype(kind)


def noise(shape, kind):
    return np.frombuffer(random.bytes(math.prod(shape) * np.dtype(kind).itemsize), kind).reshape(shape)


def pack(file, name, numbers, chunk, number, settings, encode, decode):
    """Writes an array whose pieces are packed by a function."""
    options = h5p.create(h5p.DATASET_CREATE)
    options.set_chunk(chunk)
    options.set_filter(number, h5z.FLAG_OPTIONAL, tuple(settings))
    file.require_group(name.split("/")[0])
    made = h5d.create(file.id, name.encode(), h5t.py_create(numbers.dtype, logical=True), h5s.create_simple(numbers.shape), options)
    for place in itertools.product(*(range(0, length, part) for length, part in zip(numbers.shape, chunk))):
        piece = np.zeros(chunk, numbers.dtype)
        inside = numbers[tuple(slice(start, start + part) for start, part in zip(place, chunk))]
        piece[tuple(slice(length) for length in inside.shape)] = inside
        data = piece.tobytes()
        packed = encode(data)
        assert bytes(decode(packed)) == data, name
        made.write_direct_chunk(place, packed)
    h5py.Dataset(made).attrs["sha256"] = hashlib.sha256(numbers.astype(numbers.dtype.newbyteorder("<")).tobytes()).hexdigest()


def blosc(file):
    ways = ("blosclz", "lz4", "lz4hc", "snappy", "zlib", "zstd")
    for (way, kind, shuffle), make in itertools.product(itertools.product(ways, ("u1", "<u2", "<f8"), (0, 1, 2)), (smooth, noise)):
        if make is noise and (kind != "<u2" or shuffle != 1):
            continue
        size, chunk = np.dtype(kind).itemsize, (2, 32, 13)
        # Blocks that are much smaller than a piece, so that there are several, and the last one is shorter.
        encode = lambda data: imagecodecs.blosc_encode(data, 5, compressor=way, shuffle=shuffle, typesize=size, blocksize=256 * size)
        pack(file, f"blosc/{way} {kind[-2:]} {('', 'shuffled', 'bits')[shuffle]} {make.__name__}", make((3, 40, 13), kind), chunk, 32001,
             (2, 2, size, math.prod(chunk) * size, 5, shuffle, 0), encode, imagecodecs.blosc_decode)


def lz4(file):
    for kind, block in (("u1", 1 << 30), ("<u2", 1000), (">i4", 777), ("<f8", 1 << 16)):
        for make in (smooth, noise):
            pack(file, f"lz4/{kind[-2:]} {make.__name__}", make((30, 41), kind), (16, 23), 32004, (block,),
                 lambda data: imagecodecs.lz4h5_encode(data, blocksize=min(block, len(data))), imagecodecs.lz4h5_decode)


def bits(file):
    names = {0: "alone", 2: "lz4", 3: "zstd"}
    for (way, kind), (block, chunk) in itertools.product(itertools.product(names, ("u1", "<i2", "<u4", "<f8")), ((0, (17, 61)), (64, (7, 43)))):
        size = np.dtype(kind).itemsize
        rows = block or max(8192 // size // 8 * 8, 128)

        def encode(data):
            if way == 0:
                return imagecodecs.bitshuffle_encode(data, itemsize=size, blocksize=rows)
            count = len(data) // size
            parts, start = [len(data).to_bytes(8, "big"), (rows * size).to_bytes(4, "big")], 0
            while count - start >= 8:
                length = min(rows, (count - start) // 8 * 8)
                turned = imagecodecs.bitshuffle_encode(data[start * size : (start + length) * size], itemsize=size, blocksize=length)
                part = imagecodecs.lz4_encode(turned) if way == 2 else imagecodecs.zstd_encode(turned)
                parts += [len(part).to_bytes(4, "big"), bytes(part)]
                start += length
            return b"".join([*parts, data[start * size :]])

        def decode(packed):
            if way == 0:
                return imagecodecs.bitshuffle_decode(packed, itemsize=size, blocksize=rows)
            count, at, parts = int.from_bytes(packed[:8], "big") // size, 12, []
            left = count
            while left >= 8:
                length, stored = min(rows, left // 8 * 8), int.from_bytes(packed[at : at + 4], "big")
                part = packed[at + 4 : at + 4 + stored]
                turned = imagecodecs.lz4_decode(part, out=length * size) if way == 2 else imagecodecs.zstd_decode(part)
                parts.append(bytes(imagecodecs.bitshuffle_decode(turned, itemsize=size, blocksize=length)))
                at, left = at + 4 + stored, left - length
            return b"".join([*parts, packed[at:]])

        pack(file, f"bits/{names[way]} {kind[-2:]} {block}", smooth((20, 70), kind), chunk, 32008, (0, 5, size, block, way), encode, decode)


def szip(file):
    mask = imagecodecs.SZIP.OPTION_MASK
    for kind, pixels, (differences, make) in itertools.product(("u1", "<u2", ">i2", "<f4", ">f8"), (8, 10, 16, 32), ((True, smooth), (False, smooth), (True, noise))):
        dtype, chunk = np.dtype(kind), (5, 90)
        flags = (mask.NN if differences else mask.EC) | (mask.MSB if kind[0] == ">" else mask.LSB) | mask.RAW
        width, line = dtype.itemsize * 8, min(chunk[-1], 128 * pixels)
        pack(file, f"szip/{kind.strip('<>')} {pixels} {'differences ' * differences}{make.__name__}", make((7, 130), kind), chunk, 4, (flags, pixels, width, line),
             lambda data: imagecodecs.szip_encode(data, flags, pixels, width, line, header=True),
             lambda packed: imagecodecs.szip_decode(packed, flags, pixels, width, line, header=True))
    # Long lines of the same number, of which many blocks are packed as one.
    for length in (4096, 1000):
        numbers = np.zeros((3, 4096), "<u2")
        numbers[1, 2500:], numbers[2, 70], numbers[2, 3000:] = 9, 500, 65535
        flags = mask.NN | mask.LSB | mask.RAW
        pack(file, f"szip/long {length}", numbers, (2, length), 4, (flags, 32, 16, length),
             lambda data: imagecodecs.szip_encode(data, flags, 32, 16, length, header=True),
             lambda packed: imagecodecs.szip_decode(packed, flags, 32, 16, length, header=True))


def differences(file):
    """This filter is one of those that the library has. So here h5py writes and reads."""
    for kind in ("u1", "i1", "<u2", ">i2", "<i4", ">u4", "<i8", "<u8"):
        numbers = smooth((20, 31), kind)
        for name, options in {"": {}, " with a fill value": {"fillvalue": 77}, " with 11 bits": {"scaleoffset": 11}}.items():
            if name == " with 11 bits" and np.dtype(kind).itemsize == 1:
                continue
            made = file.create_dataset(f"differences/{kind.strip('<>')}{name}", numbers.shape, kind, chunks=(9, 9), **{"scaleoffset": 0, **options})
            made[:, :25] = numbers[:, :25]
    for kind in ("<f4", ">f8"):
        for digits in (0, 2, 5):
            made = file.create_dataset(f"differences/{kind.strip('<>')} {digits} digits", (20, 31), kind, chunks=(9, 9), scaleoffset=digits, fillvalue=-3.5)
            made[:, :25] = smooth((20, 31), kind)[:, :25]
    file.create_dataset("differences/noise", data=noise((20, 31), "<i4"), chunks=(9, 9), scaleoffset=0)
    file.create_dataset("differences/one number", data=np.full((20, 31), 1234, "<u2"), chunks=(9, 9), scaleoffset=0)


path = folder / "packed.h5"
versions = ("v108", "v108")
with h5py.File(path, "w", libver=versions) as file:
    for write in (blosc, lz4, bits, szip, differences):
        write(file)
    for kind in ("u1", "<u2", "<f4"):
        pack(file, f"zstandard/{kind[-2:]}", smooth((30, 41), kind), (16, 23), 32015, (3,), imagecodecs.zstd_encode, imagecodecs.zstd_decode)
# What is rounded is only the same as in the file once that has been closed.
with h5py.File(path, "a", libver=versions) as file:
    for made in file["differences"].values():
        numbers = made[()]
        made.attrs["sha256"] = hashlib.sha256(numbers.astype(numbers.dtype.newbyteorder("<")).tobytes()).hexdigest()
    count = []
    file.visititems(lambda name, item: count.append(name) if isinstance(item, h5py.Dataset) else None)
    file.attrs["data sets"] = len(count)
packed = gzip.compress(path.read_bytes(), 9, mtime=0)
path.with_suffix(".h5.gz").write_bytes(packed)
path.unlink()
print(path.name, len(packed), "bytes", len(count), "data sets")
