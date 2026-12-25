"""Writes the pictures in this folder, so that the tests read files of other programs.

    python3 make_pictures.py

It needs numpy, Pillow and imagecodecs. The tests know the same formulas and colours.
"""

import pathlib
import struct
import zlib

import imagecodecs
import numpy
from PIL import Image

FOLDER = pathlib.Path(__file__).parent
WIDTH, HEIGHT = 11, 7

# Six colours, three in a row, of 16 x 16 pixels each. Blocks of one colour survive JPEG.
BLOCKS = [
    [(200, 60, 60), (60, 180, 70), (70, 80, 210)],
    [(220, 200, 60), (128, 128, 128), (30, 30, 30)],
]

# The first column and row of each pass of an interlaced PNG file, and the steps to the next.
PASSES = ["0088", "4088", "0448", "2044", "0224", "1022", "0112"]


def pattern(bits, channels=1):
    """Different numbers in every place, over the whole range."""
    y, x, c = numpy.mgrid[0:HEIGHT, 0:WIDTH, 0:channels]
    numbers = (4099 * x + 257 * x * y + 9973 * y + 20011 * c) % (1 << bits)
    numbers = numbers.astype(numpy.uint16 if bits > 8 else numpy.uint8)
    return numbers[..., 0] if channels == 1 else numbers


def blocks():
    """The six colours. The last column and row are cut, so nothing ends where a block does."""
    return numpy.array(BLOCKS, numpy.uint8).repeat(16, 0).repeat(16, 1)[:21, :37]


def edges():
    """Strong colours that change after every three pixels, so also between two that share one."""
    y, x = numpy.mgrid[0:21, 0:37] // 3
    return numpy.stack([(x * 97 + y * 31) % 256, (x * 53 + y * 151) % 256, (x * 191) % 256], 2).astype(numpy.uint8)


def palette(grey):
    """A colour for each number, over the whole range."""
    number = numpy.arange(256)
    channels = [number * 73 + (0 if grey else 41 * c) for c in range(3)]
    return (numpy.stack(channels, 1) % 256).astype(numpy.uint8)


def chunk(name, content):
    checksum = zlib.crc32(name + content)
    return struct.pack(">I", len(content)) + name + content + struct.pack(">I", checksum)


def interlaced(numbers, bits, colour_type):
    """A PNG file in seven passes, which none of the libraries writes."""
    header = struct.pack(">IIBBBBB", WIDTH, HEIGHT, bits, colour_type, 0, 0, 1)
    samples = b""
    for x, y, right, down in (map(int, steps) for steps in PASSES):
        for row in numbers[y::down, x::right]:
            digits = (row.reshape(-1, 1) >> numpy.arange(bits)[::-1]) & 1
            samples += b"\0" + numpy.packbits(digits.astype(numpy.uint8)).tobytes()
    chunks = chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(samples)) + chunk(b"IEND", b"")
    return b"\x89PNG\r\n\x1a\n" + chunks


def save(name, content, **options):
    """Writes a picture of Pillow, an array, or the bytes of a file."""
    if isinstance(content, bytes):
        (FOLDER / name).write_bytes(content)
        return
    if isinstance(content, numpy.ndarray):
        content = Image.fromarray(content)
    content.save(FOLDER / name, **options)


def save_png():
    colours = pattern(8, 3)
    opaque = numpy.full((HEIGHT, WIDTH), 255, numpy.uint8)
    one_colour = tuple(int(number) for number in colours[3, 5])

    save("grey1.png", Image.fromarray(pattern(1) * 255).convert("1"))
    save("grey2-interlaced.png", interlaced(pattern(2), 2, 0))
    save("grey8.png", pattern(8))
    save("grey16.png", pattern(16))
    save("grey8-alpha.png", Image.fromarray(pattern(8, 2), "LA"))
    save("grey16-alpha.png", imagecodecs.png_encode(pattern(16, 2)))
    save("colour8.png", colours)
    save("colour8-interlaced.png", interlaced(colours, 8, 2))
    save("colour8-transparent.png", colours, transparency=one_colour)
    save("colour8-alpha.png", pattern(8, 4))
    save("colour8-opaque.png", numpy.dstack([colours, opaque]))
    save("colour16.png", imagecodecs.png_encode(pattern(16, 3)))
    save("colour16-alpha.png", imagecodecs.png_encode(pattern(16, 4)))
    later = [Image.fromarray(255 - colours), Image.fromarray(colours // 2)]
    save("animated.png", colours, save_all=True, append_images=later)

    for name, bits, grey, options in [
        ("palette4.png", 4, False, {"bits": 4}),
        ("palette8-grey.png", 8, True, {}),
        ("palette8-transparent.png", 8, False, {"transparency": bytes(range(0, 256, 5))}),
    ]:
        picture = Image.fromarray(pattern(bits), "P")
        picture.putpalette(palette(grey).tobytes())
        save(name, picture, **options)


def save_jpeg():
    colour = Image.fromarray(blocks())
    save("grey.jpg", colour.convert("L"), quality=100)
    save("colour-444.jpg", colour, quality=100, subsampling="4:4:4")
    save("colour-420.jpg", colour, quality=100, subsampling="4:2:0")
    save("restarts.jpg", colour, quality=100, subsampling="4:2:0", restart_marker_blocks=1)
    save("progressive.jpg", colour, quality=100, progressive=True)
    # The numbers that the library libjpeg gives for these two are in PNG files of the same name.
    for name, subsampling in (("edges-420", "4:2:0"), ("edges-422", "4:2:2")):
        save(name + ".jpg", edges(), quality=100, subsampling=subsampling)
        save(name + ".png", numpy.asarray(Image.open(FOLDER / (name + ".jpg"))))
    in_rgb = {"colorspace": "RGB", "outcolorspace": "RGB"}
    save("rgb.jpg", imagecodecs.jpeg8_encode(blocks(), 100, **in_rgb))

    # Stored turned to the left, as by a phone that was held upright.
    exif = Image.Exif()
    exif[0x010F], exif[0x0112] = "a camera", 6
    turned = colour.transpose(Image.Transpose.ROTATE_90)
    save("held-upright.jpg", turned, quality=100, subsampling="4:4:4", exif=exif)

    # These are not supported.
    save("cmyk.jpg", colour.convert("CMYK"))
    save("restarts-progressive.jpg", colour, progressive=True, restart_marker_blocks=2)
    save("twelve-bits.jpg", imagecodecs.jpeg_encode(pattern(12), bitspersample=12))
    save("lossless.jpg", imagecodecs.jpeg_encode(pattern(8), lossless=True))
    save("jpeg-ls.jpg", imagecodecs.jpegls_encode(pattern(8)))


save_png()
save_jpeg()
