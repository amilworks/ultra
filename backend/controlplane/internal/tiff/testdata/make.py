"""Writes the files in this directory with tifffile. tifffile_test.go knows the number of every
sample. Run it here, with a Python that has numpy, tifffile, imagecodecs and Pillow:

    python make.py
"""

import struct
from io import BytesIO

import imagecodecs
import numpy as np
from PIL import Image
from tifffile import TiffFile, TiffWriter, imwrite


def numbers(dtype, t=1, c=1, z=1, y=7, x=5):
    """The samples of a picture along the axes t c z y x, each with a number of its own."""
    t, c, z, y, x = np.ogrid[:t, :c, :z, :y, :x]
    number = (x + 50 * y + 3000 * z + 20000 * c + 90000 * t) * 0x1e3779b97f4a7c15
    if dtype == 'bool':
        return number >> 7 & 1 == 1
    if dtype == 'f2':
        number = number >> 53  # It has only so few digits.
    if dtype.startswith('f'):
        number = number / 4
    return number.astype(dtype)


def save(name, data, **options):
    imwrite(name + '.tif', data, **{'photometric': 'minisblack', 'metadata': None, **options})


def side_by_side(data):
    """A plane in which the channels are the samples of each pixel."""
    return data[0, :, 0].transpose(1, 2, 0)


strips = {'rowsperstrip': 4}
tiles = {'tile': (16, 16)}

# One sample for each pixel, in strips or tiles that reach over the edge.
small = {'z': 2}
large = {'z': 2, 'y': 18, 'x': 35}
save('strips-i2-big', numbers('i2', **small)[0, 0], byteorder='>', bigtiff=True, **strips)
save('strips-u1-lzw-2', numbers('u1', **small)[0, 0], compression='lzw', predictor=2, **strips)
save('strips-u2-packbits', numbers('u2', **small)[0, 0], byteorder='>', compression='packbits', **strips)
save('strips-i8-zstd', numbers('i8', **small)[0, 0], compression='zstd', **strips)
save('strips-f4-deflate-3', numbers('f4', **small)[0, 0], compression='zlib', predictor=3, **strips)
save('strips-bool', numbers('bool', x=21)[0, 0], **strips)
save('strips-bool-lzw', numbers('bool', x=21)[0, 0], compression='lzw', **strips)
save('tiles-i1', numbers('i1', **large)[0, 0], **tiles)
save('tiles-i2-lzw-2', numbers('i2', **large)[0, 0], compression='lzw', predictor=2, **tiles)
save('tiles-u4-deflate-2', numbers('u4', **large)[0, 0], byteorder='>', bigtiff=True, compression='zlib',
     predictor=2, **tiles)
save('tiles-f8-lzw-3', numbers('f8', y=18, x=35)[0, 0], byteorder='>', compression='lzw', predictor=3, **tiles)
save('tiles-u8-old-deflate', numbers('u8', y=18, x=35)[0, 0], compression='deflate', **tiles)
save('strip-u8-lzw', numbers('u8', y=30, x=20)[0, 0], compression='lzw')  # so long that it fills the table
save('strips-f2-big', numbers('f2', **small)[0, 0], byteorder='>', **strips)
save('tiles-f2-lzw-3', numbers('f2', y=18, x=35)[0, 0], byteorder='>', compression='lzw', predictor=3, **tiles)

# Several samples for each pixel, side by side or apart.
save('rgb', side_by_side(numbers('u1', c=3, y=18, x=35)), photometric='rgb', compression='lzw', predictor=2, **tiles)
save('rgb-apart', numbers('u2', c=3)[0, :, 0], photometric='rgb', planarconfig='separate', compression='zlib',
     predictor=2, **strips)
save('rgba', side_by_side(numbers('u1', c=4)), photometric='rgb', extrasamples=['unassalpha'], **strips)
save('rgba-u2', side_by_side(numbers('u2', c=4)), photometric='rgb', extrasamples=['assocalpha'], **strips)
save('five', side_by_side(numbers('f4', c=5)), planarconfig='contig', byteorder='>', **strips)
save('five-f2', side_by_side(numbers('f2', c=5)), planarconfig='contig', **strips)
save('five-f2-apart', numbers('f2', c=5)[0, :, 0], planarconfig='separate', compression='zlib', predictor=3, **strips)

# Tiles that reach over both edges, of all that a picture of Go can hold.
edges = {'y': 17, 'x': 19}
save('tiles-bool', numbers('bool', **edges)[0, 0, 0], compression='packbits', **tiles)
save('tiles-u1-deflate', numbers('u1', **edges)[0, 0, 0], compression='zlib', **tiles)
save('tiles-u1-zstd-big', numbers('u1', **edges)[0, 0, 0], byteorder='>', bigtiff=True, compression='zstd', **tiles)
save('tiles-palette', numbers('u1', **edges)[0, 0, 0], photometric='palette', compression='lzw', **tiles,
     colormap=np.array([np.arange(256) ^ 85, 255 - np.arange(256), np.arange(256) * 7 % 256], 'u2') * 257)
save('rgb-u2', side_by_side(numbers('u2', c=3, **edges)), photometric='rgb', byteorder='>', compression='zlib',
     predictor=2, **tiles)

# What the pages of a file mean. If tifffile makes up the identifier of an OME file, it contains the
# address of the computer.
identifier = '00000000-0000-4000-8000-000000000000'
save('ome', numbers('u2', t=2, c=3, z=4).transpose(2, 0, 1, 3, 4), ome=True, metadata={
    'axes': 'ZTCYX', 'Name': 'cells', 'PhysicalSizeX': 0.25, 'PhysicalSizeY': 0.5, 'PhysicalSizeZ': 700,
    'PhysicalSizeZUnit': 'nm', 'TimeIncrement': 90, 'Channel': {'Name': ['DAPI', 'GFP', 'a < b']},
    'UUID': identifier})
save('imagej', numbers('u2', t=2, c=3, z=4).transpose(0, 2, 1, 3, 4), imagej=True, resolution=(4, 2),
     metadata={'axes': 'TZCYX', 'unit': 'um', 'spacing': 0.7, 'finterval': 90})
save('imagej-first-page', numbers('f4', c=2, z=3)[0].transpose(1, 0, 2, 3), imagej=True, truncate=True,
     metadata={'axes': 'ZCYX'})
# Without names for the axes tifffile says that these are nine channels.
save('imagej-unnamed', numbers('u2', z=9)[0, 0], imagej=True, resolution=(4, 2),
     metadata={'unit': 'um', 'spacing': 0.5})


def palette(*brightest):
    """The colours from black to one of them: red for 256 numbers, then green, then blue."""
    return np.array([np.linspace(0, most, 256) for most in brightest], 'u1')


several = np.concatenate([palette(255, 0, 0)[:1], palette(255, 0, 0)[1:, ::-1] + 7])
save('imagej-display', numbers('u2', c=4, z=2)[0].transpose(1, 0, 2, 3), imagej=True, byteorder='>', metadata={
    'axes': 'ZCYX', 'spacing': 4, 'LUTs': [palette(0, 0, 255), palette(0, 255, 0), palette(255, 255, 255), several],
    'Ranges': (100, 3000, 200.5, 2500, 0, 4095, 5, 5), 'Labels': [f'slice {i}' for i in range(8)]})
# Bio-Formats writes a palette only for the channels that have a colour.
with TiffWriter('palettes.tif') as file:
    described = {'description': '<OME><Image><Pixels DimensionOrder="XYCZT" Type="uint8" SizeX="5" SizeY="7" '
                 'SizeC="2" SizeZ="2" SizeT="1"><TiffData/></Pixels></Image></OME>'}
    for grey, green in numbers('u1', c=2, z=2)[0].transpose(1, 0, 2, 3):
        file.write(grey, photometric='minisblack', metadata=None, **described)
        file.write(green, photometric='palette', colormap=palette(0, 255, 0) * np.uint16(257), metadata=None)
        described = {}
save('shaped', numbers('u1', c=2, z=3)[0], metadata={'axes': 'CZYX', 'name': 'an array'})
save('shaped-f2-first-page', numbers('f2', c=2, z=3)[0], truncate=True, metadata={'axes': 'CZYX'})
with TiffWriter('levels.tif', ome=True) as file:
    options = {'photometric': 'minisblack', 'compression': 'zlib', **tiles}
    file.write(numbers('u2', c=2, y=20, x=36)[0, :, 0], subifds=2,
               metadata={'axes': 'CYX', 'UUID': identifier}, **options)
    file.write(numbers('u2', c=2, y=10, x=18)[0, :, 0], subfiletype=1, **options)
    file.write(numbers('u2', c=2, y=5, x=9)[0, :, 0], subfiletype=1, **options)


def mosaic(y, x, along_y, along_x):
    """A picture with structure everywhere that takes little room."""
    y, x = np.ogrid[:y, :x]
    return ((y // 4 * along_y + x // 4 * along_x) % 8 * 30).astype('u1')


# Smaller copies as a script writes them: nothing in the file says that they are any. In the last file there are none.
with TiffWriter('copies.tif') as file:
    for step in 1, 2, 4:
        file.write(mosaic(64, 96, 3, 5)[::step, ::step], photometric='minisblack', compression='zlib')
stack = np.stack([mosaic(48, 72, along_y, 3) for along_y in (1, 2, 5)])
with TiffWriter('copies-stack.tif') as file:
    options = {'photometric': 'minisblack', 'compression': 'lzw', 'metadata': None}
    file.write(stack, **options)
    file.write(stack.reshape(3, 16, 3, 24, 3).mean(axis=(2, 4)).round().astype('u1'), **options)
with TiffWriter('copies-none.tif') as file:
    options = {'photometric': 'minisblack', 'compression': 'zlib', 'tile': (32, 32)}
    file.write(mosaic(64, 64, 3, 5), **options)
    file.write((mosaic(64, 64, 3, 5)[::2, ::2] > 120) * np.uint8(255), **options)
    file.write(mosaic(32, 32, 2, 3), **options)


def fluoview(*axes):
    """The header of FluoView. It has room for ten axes: a name, how many samples or planes there are, where
    the first one lies, how far they lie apart, and a unit."""
    unused = [(b'', 1, 0, 0, b'')] * (10 - len(axes))
    return bytes(284) + b''.join(struct.pack('<16sidd64s', *axis) for axis in [*axes, *unused])


header = fluoview((b'X ', 5, 0, 0.25, b'\xb5m'), (b'Y ', 7, 0, 0.5, b'\xb5m'),
                  (b'Z ', 3, -9, 0.7, b'\xb5m'), (b'Ch', 2, 0, 0, b'  '))
save('fluoview', numbers('u2', c=2, z=3)[0], extratags=[(34361, 'B', len(header), header, True)])

def place_of(file, page, tag):
    """Where the directory of a page has the value of a tag, or its place."""
    at, = struct.unpack_from('<I', file, 4)
    while True:
        count, = struct.unpack_from('<H', file, at)
        if page == 0:
            return next(at + 2 + 12 * i + 8 for i in range(count) if struct.unpack_from('<H', file, at + 2 + 12 * i)[0] == tag)
        at, = struct.unpack_from('<I', file, at + 2 + 12 * count)
        page -= 1


# A file as the LSM microscopes of Zeiss wrote it. Behind every page is a preview, packed strips are said to be
# as long as what is in them, and the bits of the two channels stand at the end of the file.
data = numbers('u2', t=2, c=2, z=3).transpose(0, 2, 1, 3, 4)
names = b''.join(struct.pack('<I', len(name)) + name for name in (b'Ch1-T1\0', b'Ch2\0'))
behind = {
    'bits': struct.pack('<HH', 16, 16),
    'channels': struct.pack('<IiiIIi', 32 + len(names), 2, 2, 24, 32, 0) + bytes((255, 0, 0, 0, 0, 255, 0, 0)) + names,
    'times': struct.pack('<iidd', 24, 2, 10, 12.5),
}
header = bytearray(272)
struct.pack_into('<IIiiiiii', header, 0, 0x0400494C, len(header), 5, 7, 3, 2, 2, 3)
struct.pack_into('<ddd', header, 40, 0.25e-6, 0.5e-6, 2e-6)
struct.pack_into('<H', header, 88, 6)  # slices, again and again
extra = [(34412, 'B', len(header), bytes(header), True)]
with TiffWriter('lsm.tif') as file:
    for page in data.reshape(6, 2, 7, 5):
        file.write(page, photometric='minisblack', planarconfig='separate', compression='lzw', predictor=2,
                   metadata=None, extratags=extra)
        file.write(np.full((3, 4, 6), 9, 'u1'), photometric='rgb', planarconfig='separate', subfiletype=1, metadata=None)
        extra = ()
with open('lsm.tif', 'rb') as file:
    changed = bytearray(file.read())
places = {}
for name, content in behind.items():
    places[name] = len(changed)
    changed += content
for page in range(0, 12, 2):
    struct.pack_into('<I', changed, place_of(changed, page, 258), places['bits'])
    struct.pack_into('<HH', changed, place_of(changed, page, 279), 70, 70)
header, = struct.unpack_from('<I', changed, place_of(changed, 0, 34412))
struct.pack_into('<I', changed, header + 108, places['channels'])
struct.pack_into('<I', changed, header + 132, places['times'])
with open('lsm.tif', 'wb') as file:
    file.write(changed)
with TiffFile('lsm.tif') as file:
    assert file.is_lsm and np.array_equal(file.asarray(), data), 'tifffile reads other samples'
    assert file.lsm_metadata['ChannelColors']['ColorNames'] == ['Ch1-T1', 'Ch2'], 'tifffile reads other names'
    assert list(file.lsm_metadata['TimeStamps']) == [10, 12.5], 'tifffile reads other times'

# JPEG, with numbers that change slowly. Coarser colours need whole tiles, or they mix with what
# lies behind the edge.
y, x, c = np.ogrid[:32, :32, :4]
smooth = (20 + 3 * x + 2 * y + 15 * c).astype('u1')
jpeg = {'compression': 'jpeg', 'photometric': 'rgb', **tiles}
save('jpeg-ycbcr', smooth[..., :3], subsampling=(2, 2), **jpeg, compressionargs={'level': 100})
save('jpeg-rgb', smooth[:20, :30, :3], subsampling=(1, 1), **jpeg,
     compressionargs={'level': 100, 'outcolorspace': 'RGB'})


def bare(tile):
    """A tile with four components as libtiff writes it: without its tables, which all tiles share,
    and without the marker which says that they are four."""
    stream = imagecodecs.jpeg8_encode(tile, level=100, colorspace='CMYK', outcolorspace='CMYK')
    kept, tables, at = stream[:2], stream[:2], 2
    while stream[at + 1] != 0xDA:
        end = at + 2 + int.from_bytes(stream[at + 2:at + 4], 'big')
        if stream[at + 1] in (0xDB, 0xC4):
            tables += stream[at:end]
        elif stream[at + 1] != 0xEE:
            kept += stream[at:end]
        at = end
    return kept + stream[at:], tables + b'\xff\xd9'


packed = [bare(smooth[top:top + 16, left:left + 16]) for top in (0, 16) for left in (0, 16)]
save('jpeg-rgba', iter([tile for tile, _ in packed]), shape=(20, 30, 4), dtype='u1',
     extrasamples=['unassalpha'], subsampling=(1, 1), jpegtables=packed[0][1], **jpeg,
     compressionargs={'outcolorspace': 'RGB'})

progressive = BytesIO()
Image.fromarray(smooth[:16, :16, 0]).save(progressive, 'JPEG', quality=100, progressive=True)
save('jpeg-progressive', iter([progressive.getvalue()]), shape=(16, 16), dtype='u1', tile=(16, 16),
     compression='jpeg')
