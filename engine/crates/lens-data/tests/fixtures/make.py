"""Writes chunks and stores for the tests of `lens-data`, with the libraries that people use.

The results are in the repository: neither a build nor a test runs this. To make them again,
run these commands in this folder. Same versions, same bytes.

    uv run --no-project --python 3.13 --with 'numcodecs[crc32c]==0.17.1' --with zarr==3.4.2 \
        --with zstandard==0.26.0 --with crc32c==2.9.post0 --with numpy==2.5.5 make.py
    uv run --no-project --python 3.12 --with numcodecs==0.15.2 --with zarr==2.18.7 \
        --with numpy==2.5.5 make.py

The first writes `chunks` and `zarr3`, the second `zarr2`, because Zarr 2 does not run with
the current numcodecs. Each is a `.bin` with bytes in a row and a `.json` that says what they
are. `[a, n]` in it stands for `n` bytes from `a` on.
"""

import functools
import gzip
import json
import struct
import tempfile
import zlib
from pathlib import Path

import numcodecs
import numpy as np
import zarr

HERE = Path(__file__).parent
random = np.random.default_rng(20261222)

# gzip notes the time. With the real one, the results would differ every time.
gzip.time.time = lambda: 1_700_000_000


class Pack:
    """Collects bytes, the same ones only once."""

    def __init__(self):
        self.bytes = bytearray()
        self.places = {}

    def put(self, content):
        content = bytes(content)
        if content not in self.places:
            self.places[content] = [len(self.bytes), len(content)]
            self.bytes += content
        return self.places[content]

    def write(self, name, entries):
        versions = {"numcodecs": numcodecs.__version__, "zarr": zarr.__version__}
        lines = ",\n".join(json.dumps(entry) for entry in entries)
        text = f'{{"versions": {json.dumps(versions)}, "entries": [\n{lines}\n]}}\n'
        (HERE / f"{name}.json").write_text(text)
        (HERE / f"{name}.bin").write_bytes(self.bytes)
        print(f"{name}: {len(entries)} entries, {len(self.bytes)} + {len(text)} bytes")


def samples(size, count):
    """The bytes of `count` samples of `size` bytes. Every byte climbs in steps of its own. The
    lowest one is noise at first, and the end is zero."""
    place = np.arange(count)
    steps = [place // (16 + 5 * byte) * (7 + 2 * byte) for byte in range(size)]
    content = np.stack(steps, axis=1).astype("u1")
    content[: count // 8, 0] = random.integers(0, 256, count // 8)
    content[count * 3 // 4 :] = 0
    return content.reshape(-1)


def chunks():
    import zstandard
    from numcodecs import CRC32C, LZ4, Blosc, GZip, Zlib, Zstd

    pack, entries = Pack(), []

    def add(name, codecs, plain, times=1, stored=None):
        """`plain` is repeated `times` times. `codecs` are in the order of writing."""
        content = plain.tobytes() if isinstance(plain, np.ndarray) else plain
        if stored is None:
            stored = np.tile(plain, times) if isinstance(plain, np.ndarray) else plain * times
            for codec in codecs:
                stored = codec.encode(stored)
        entries.append({
            "name": name,
            "codecs": [codec.get_config() for codec in codecs],
            "plain": pack.put(content),
            "times": times,
            "stored": pack.put(stored),
        })

    picture = {size: samples(size, 2560 // size).view(f"<u{size}") for size in (1, 2, 4, 8)}
    small, noise, flat = picture[2][:300], random.bytes(1000), b"\x2a" * 2560

    # With zstd these are two blocks of 1024 bytes and a shorter one. With the others it is
    # one block, split into a stream for each byte of a sample: c-blosc makes theirs larger.
    for compressor in ("blosclz", "lz4", "lz4hc", "zlib", "zstd"):
        for shuffle in (Blosc.NOSHUFFLE, Blosc.SHUFFLE, Blosc.BITSHUFFLE):
            for size, plain in picture.items():
                codec = Blosc(compressor, shuffle=shuffle, blocksize=1024)
                add(f"blosc {compressor} shuffle {shuffle} size {size}", [codec], plain)

    # What does not divide evenly. Compressor, bytes in a sample, in a block, and in all.
    for compressor, size, block, length in (
        # The least samples for which c-blosc splits a block, and one fewer.
        ("lz4", 8, 1024, 1024),
        ("lz4", 8, 1016, 1016),
        # Sizes that no number has, and an end that is not a whole sample.
        ("lz4", 3, 2048, 2600),
        ("lz4", 4, 2048, 2563),
        ("zstd", 4, 2048, 2563),
        ("lz4", 12, 2048, 2500),
        ("lz4", 16, 2048, 2564),
        ("lz4", 17, 136 * 17, 2500),
        ("lz4", 255, 2048, 2500),
    ):
        plain = samples(size, length // size + 1)[: length - 3].tobytes() + b"end"
        for shuffle in (Blosc.SHUFFLE, Blosc.BITSHUFFLE):
            codec = Blosc(compressor, shuffle=shuffle, blocksize=block, typesize=size)
            name = f"blosc {compressor} shuffle {shuffle} size {size} in {length}"
            add(name, [codec], plain)
    add("blosc not compressed", [Blosc("lz4", clevel=0)], small)
    add("blosc tiny", [Blosc("lz4")], picture[2][:50])
    add("blosc noise", [Blosc("lz4")], noise)
    add("blosc flat", [Blosc("lz4")], flat)
    # Several blocks also for those that are split.
    for compressor, shuffle in (("blosclz", 1), ("lz4", 2), ("zstd", 2)):
        codec = Blosc(compressor, clevel=1, shuffle=shuffle)
        add(f"blosc {compressor} large", [codec], picture[4], times=40)
    # Nothing is repeated except the whole, more than 8191 bytes later.
    far = b"".join(random.bytes(16) * 8 for _ in range(70))
    add("blosc blosclz far matches", [Blosc("blosclz", 9, 0, blocksize=17920)], far, times=2)

    for name, codec in (
        ("zstd fast", Zstd(level=-5)),
        ("zstd", Zstd(level=1)),
        ("zstd slow with checksum", Zstd(level=19, checksum=True)),
        ("gzip fast", GZip(level=1)),
        ("gzip slow", GZip(level=9)),
        ("zlib fast", Zlib(level=1)),
        ("zlib slow", Zlib(level=9)),
        ("lz4", LZ4()),
        ("lz4 fast", LZ4(acceleration=10)),
    ):
        add(name, [codec], picture[2])
        add(f"{name}, large", [codec], picture[4], times=60)
    add("gzip not compressed", [GZip(level=0)], small)
    add("zlib not compressed", [Zlib(level=0)], small)
    for name, codec in (("zstd", Zstd()), ("gzip", GZip()), ("zlib", Zlib()), ("lz4", LZ4())):
        add(f"{name}, noise", [codec], noise)
        add(f"{name}, flat", [codec], flat)
        add(f"{name}, one byte", [codec], b"\x2a")

    plain = picture[2].tobytes()
    halves = plain[:1000], plain[1000:]
    frames = [Zstd(level=3).encode(half) for half in halves]
    note = struct.pack("<II", 0x184D2A50, 5) + b"hello"
    add("zstd frames", [Zstd()], plain, stored=b"".join(frames))
    add("zstd frames and a note", [Zstd()], plain, stored=frames[0] + note + frames[1])
    for name, options in (("zstd", {}), ("zstd with checksum", {"write_checksum": True})):
        writer = zstandard.ZstdCompressor(level=3, write_content_size=False, **options)
        add(f"{name} without a size", [Zstd()], plain, stored=writer.compress(plain))

    members = [GZip(level=6).encode(half) for half in halves]
    add("gzip members", [GZip()], plain, stored=b"".join(members))
    add("gzip filled up with zeros", [GZip()], plain, stored=members[0] + members[1] + bytes(500))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "picture.raw.gz")
        with gzip.GzipFile(path, "wb") as file:
            file.write(plain)
        add("gzip with a name", [GZip()], plain, stored=path.read_bytes())

    for name, strategy, window in (
        ("fixed codes", zlib.Z_FIXED, 15),
        ("codes without matches", zlib.Z_HUFFMAN_ONLY, 15),
        ("runs", zlib.Z_RLE, 15),
        ("a small window", zlib.Z_DEFAULT_STRATEGY, 9),
    ):
        writer = zlib.compressobj(6, zlib.DEFLATED, window, 8, strategy)
        stored = writer.compress(plain) + writer.flush()
        add(f"zlib with {name}", [Zlib()], plain, stored=stored)

    blosc = Blosc("zstd", shuffle=2)
    add("checksum", [CRC32C()], small)
    add("zstd in a checksum", [Zstd(), CRC32C()], picture[2])
    add("checksum in zstd", [CRC32C(), Zstd()], picture[2])
    add("blosc in gzip", [blosc, GZip()], picture[2])
    add("noise in lz4 in zlib", [LZ4(), Zlib()], noise)
    add("everything in everything", [blosc, LZ4(), CRC32C(), GZip(), Zstd(), CRC32C()], picture[2])

    pack.write("chunks", entries)


SHAPE, CHUNK = (3, 20, 30), (2, 8, 16)
AXES = [{"name": name, "type": "space", "unit": "micrometer"} for name in "zyx"]
SCALE = [{"type": "scale", "scale": [1.0, 0.5, 0.5]}]
MULTISCALES = {"axes": AXES, "datasets": [{"path": "0", "coordinateTransformations": SCALE}]}


@functools.cache
def volume(kind):
    """A picture whose first chunk is empty."""
    kind = np.dtype(kind)
    if kind.kind == "f":
        values = samples(2, 1800).view("<u2") / 7
    else:
        values = samples(kind.itemsize, 1800).view(f"<u{kind.itemsize}")
    values = values.astype(kind).reshape(SHAPE)
    values[:2, :8, :16] = 0
    return values


def stores(name, makers):
    """`makers` fill a folder and return what they wrote, or nothing if we cannot read it."""
    pack, entries = Pack(), []
    for title, make in makers.items():
        with tempfile.TemporaryDirectory() as folder:
            values = make(folder)
            paths = sorted(path for path in Path(folder).rglob("*") if path.is_file())
            files = {str(path.relative_to(folder)): pack.put(path.read_bytes()) for path in paths}
        entry = {"name": title, "files": files}
        if values is not None:
            little = values.astype(values.dtype.newbyteorder("<"))
            entry |= {"type": little.dtype.str, "shape": SHAPE, "plain": pack.put(little.tobytes())}
        entries.append(entry)
    pack.write(name, entries)


def zarr2():
    from numcodecs import BZ2, LZ4, LZMA, Blosc, Delta, GZip, Zlib, Zstd

    def array(kind, readable=True, **options):
        def make(folder):
            group = zarr.group(store=zarr.DirectoryStore(folder))
            group.attrs["multiscales"] = [{"version": "0.4", **MULTISCALES}]
            values = volume(kind) if readable else np.zeros(SHAPE, kind)
            options.setdefault("dimension_separator", "/")
            group.create_dataset("0", data=values, chunks=CHUNK, write_empty_chunks=False, **options)
            return values if readable else None

        return make

    stores("zarr2", {
        "as Zarr writes by itself": array("<u2", dimension_separator="."),
        "blosc zstd bits": array("<u4", compressor=Blosc("zstd", 3, Blosc.BITSHUFFLE)),
        "blosc blosclz bytes": array("<f4", compressor=Blosc("blosclz", 9, Blosc.SHUFFLE)),
        "zstd": array("<i2", compressor=Zstd(3)),
        "gzip": array("|u1", compressor=GZip(5)),
        "zlib, big-endian": array(">u2", compressor=Zlib(1)),
        "lz4, fastest dimension first": array("<u2", compressor=LZ4(), order="F"),
        "not compressed": array("|i1", compressor=None),
        "refused: bz2": array("<u2", False, compressor=BZ2()),
        "refused: lzma": array("<u2", False, compressor=LZMA()),
        "refused: filter delta": array("<u2", False, filters=[Delta("<u2")]),
    })


def zarr3():
    from zarr.codecs import BloscCodec, BytesCodec, Crc32cCodec, GzipCodec, ShardingCodec
    from zarr.codecs import TransposeCodec, ZstdCodec
    from zarr.codecs import numcodecs as more

    def array(kind, readable=True, zarr_format=3, **options):
        def make(folder):
            ome = {"multiscales": [MULTISCALES]}
            attributes = {"ome": {"version": "0.5", **ome}} if zarr_format == 3 else ome
            group = zarr.open_group(folder, mode="w", zarr_format=zarr_format, attributes=attributes)
            options.setdefault("chunks", CHUNK)
            stored = group.create_array("0", shape=SHAPE, dtype=kind, fill_value=0, **options)
            if not readable:
                return None
            stored[...] = volume(kind)
            return stored[...]

        return make

    shards = {"shards": (2, 16, 32)}
    stores("zarr3", {
        "as Zarr writes by itself": array("<u2"),
        "as Zarr writes Zarr 2": array("<u2", zarr_format=2),
        "blosc zstd bits": array("<u2", compressors=BloscCodec(cname="zstd", shuffle="bitshuffle")),
        "blosc lz4 bytes": array("<f4", compressors=BloscCodec(cname="lz4", shuffle="shuffle")),
        "gzip and a checksum": array("|u1", compressors=[GzipCodec(level=5), Crc32cCodec()]),
        "zstd with checksum": array("<i2", compressors=ZstdCodec(level=3, checksum=True)),
        "not compressed": array("<u4", compressors=None),
        "transposed, big-endian": array(
            "<u2", serializer=BytesCodec(endian="big"), filters=TransposeCodec(order=(2, 0, 1))
        ),
        "shards": array("<u2", **shards),
        "shards with the index in front": array(
            "<u2",
            chunks=(2, 16, 32),
            compressors=None,
            serializer=ShardingCodec(
                chunk_shape=CHUNK,
                codecs=[BytesCodec(), BloscCodec(cname="lz4", shuffle="shuffle"), Crc32cCodec()],
                index_location="start",
            ),
        ),
        "numcodecs.zlib": array("<u2", compressors=more.Zlib(level=5)),
        "numcodecs.lz4": array("<u2", compressors=more.LZ4()),
        "numcodecs.gzip": array("<u2", compressors=more.GZip(level=5)),
        "numcodecs.zstd and numcodecs.crc32c": array(
            "<u2", compressors=[more.Zstd(level=5), more.CRC32C()]
        ),
        "numcodecs.blosc": array("<u2", compressors=more.Blosc(cname="zlib", shuffle=1)),
        "refused: numcodecs.bz2": array("<u2", False, compressors=more.BZ2()),
        "refused: numcodecs.lzma": array("<u2", False, compressors=more.LZMA()),
        "refused: numcodecs.delta": array("<u2", False, filters=more.Delta(dtype="<u2")),
        "refused: numcodecs.shuffle": array("<u2", False, compressors=more.Shuffle(elementsize=2)),
        "refused: numcodecs.adler32": array("<u2", False, compressors=more.Adler32()),
    })


if zarr.__version__.startswith("2."):
    zarr2()
else:
    chunks()
    zarr3()
