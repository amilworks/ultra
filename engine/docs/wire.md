# What the server sends

The server sends the numbers in a file and says what they mean. It renders nothing but the small
pictures in lists (section 7). Every file reaches the browser in one form: **OME-Zarr over HTTP**,
plus a small `ultra` block for facts OME-Zarr has no place for. A file that is not OME-Zarr is
presented as one.

This has three consequences:

- One reader, in Rust, understands every source.
- An OME-Zarr store is served as it was uploaded. Of any other file, level 0 has the numbers
  that are in it. Only a palette is replaced by its colours, and a transparent PNG is laid over
  white (section 3).
- Windows, colours, slices and projections are never part of a request, so changing them
  costs no request, and a chunk never has to be fetched twice.

## 1. The document

```
GET /v2/uploads/{id}/lens
GET /v2/uploads/{id}/lens?image=1&semantics=labels
```

Both parameters may be left out. `image` opens another picture of a file that holds several, or
a well or a field of a plate.
`semantics` says what the numbers are, if the user knows better than the file, or if a look at the
samples has shown it (`picture.md`, "Numbers of objects"). It decides how coarser levels are made
(section 3) and comes back in the document. Another value than those below is `400`.

```jsonc
{
  "format": "ultra-lens",
  "version": 1,
  // Relative to this document's URL. Holds the content version, see section 2.
  "store": "lens/store/3f9c2a7be1d04c55/",
  // Path of the picture inside the store, without slashes at the ends. "" is the root.
  "image": "",
  // Every metadata file the picture needs, by path in the store. Of an OME-Zarr store it is
  // the text of each file, unchanged. Writers put a bare NaN into JSON, which only the reader
  // can deal with.
  "metadata": {
    "zarr.json": "{\"zarr_format\": 3, \"node_type\": \"group\", \"attributes\": {\"ome\": {}}}",
    "0/zarr.json": "{\"zarr_format\": 3, \"node_type\": \"array\"}"
  },
  // Optional facts. Each one that is present wins over the OME-Zarr metadata.
  "ultra": {
    "name": "brain.nii",
    "semantics": "intensity",
    "space": {
      "index_to_world": [2, 0, 0, -90, 0, 2, 0, -126, 0, 0, 2, -72],
      "unit": "millimeter",
      "frame": "patient"
    },
    "channels": [
      {
        "name": "CT", "color": "#ffffff", "inverted": false,
        // Only if the file itself says which channels are on at first.
        "active": true,
        "window": [-160, 240],
        "slope": 1, "intercept": -1024, "unit": "HU"
      }
    ],
    "time": { "step": 0.8, "unit": "second", "at": [0, 0.8, 2.4] },
    "no_data": -9999,
    "images": [{ "path": "0", "name": "Overview" }],
    // The levels from this one on are not stored. The server computes them from level 0.
    "computed_from": 1,
    // Level 0 once more, in chunks for slices across x and for slices across y.
    "across": { "x": "across/x", "y": "across/y" },
    "notes": ["space:sform"],
    "preparing": { "progress": 0.42, "times": 12 }
  }
}
```

One more fact, `masks`, is not for the reader but for the interface:

```jsonc
{
  "masks": {
    // The digest that the catalogue holds of the file. What is saved belongs to it.
    "source_sha256": "b5bb9d8014a0f9b1d61e21e796d78dccdf1352f23cd32812f4850b878ae4944c",
    // Whether the caller may change the file.
    "may_save": true,
    // Entries of `ultra_viewer_calibration_v1` as they are stored, the previous viewer's among them.
    "saved": [
      {
        "channel": 0, "t": 0, "render_mode": "mask", "revision": 3,
        "threshold_method": "manual", "threshold_value": 1500, "threshold_foreground": "above",
        // Otsu's threshold at the time of saving, and which samples it is from.
        "threshold_provenance": {
          "method": "otsu-256-v1", "value": 1310, "domain": "raw", "foreground": "above",
          "channel": 0, "t": 0, "bins": 256,
          "sample_scope": "volume", "sample_count": 38400, "z_samples": [0, 1, 2, 3, 4, 5, 6, 7],
          "sampling_algorithm": "scalar-profile-otsu-256-v1", "sampling_strategy": "exact",
          "source_sha256": "b5bb9d8014a0f9b1d61e21e796d78dccdf1352f23cd32812f4850b878ae4944c"
        }
      }
    ]
  }
}
```

| Field | Meaning |
|---|---|
| `metadata` | For Zarr v3 the `zarr.json` of the picture's group and of each array in its `multiscales` and in `across`. For Zarr v2 the `.zgroup`, `.zattrs` and `.zarray` files. The server finds the arrays through `multiscales[0].datasets[].path` and reads nothing else into the document. If `?semantics=` leads to other levels, the `zarr.json` of the group names those, and is then not the text that lies in the store |
| `name` | The name of the picture in the file, else the name of the upload. Left out for an OME-Zarr store: the reader finds the name in the metadata |
| `semantics` | `intensity`, `labels` or `rgb`. Without it the reader decides from the metadata, and never from the pixels |
| `index_to_world` | Three rows of four numbers, row by row. Carries the index `(x, y, z, 1)` of a **sample centre** of level 0 to world coordinates |
| `frame` | `patient`: +x right, +y front, +z head (RAS+). `image`: +x right, +y down, +z away |
| `unit` | A unit name as OME-Zarr spells it. Left out when the file gives none; never guessed |
| `channels` | One entry per channel in storage order, or left out. The server sends `name`, `color`, `inverted`, `window`, `slope`, `intercept` and `unit`, each only if the file says so |
| `inverted` | `true` for a scan in which 0 is white. The samples stay as they are |
| `window` | In physical units, `[dark, bright]` |
| `slope`, `intercept` | `physical = slope · code + intercept` |
| `time` | How far the time points are apart. `at` says when each of them begins, in the same `unit`, and is only there if the steps are not all alike. `step` is their average then |
| `no_data` | A stored code, not a physical value. The server sends the one that GDAL writes into a TIFF |
| `images` | The pictures in a file that holds several. `GET …/lens?image={path}` opens another one |
| `computed_from` | The number of the first level that is not stored. The server computes it, and all after it, from level 0 when somebody asks for a part. Left out if all are stored, and for a video |
| `across` | The arrays that have level 0 in chunks for slices across `x` and across `y`, by their paths in the group of the picture. One of them, or the fact as a whole, is left out where slices are better cut from the chunks of level 0. See **Chunks for slices across x and y** in section 3 |
| `video` | The chunks of this picture are not in the store. The reader makes them from the file with the decoder of the browser. See **Videos** in section 3 |
| `plate` | In place of `images`, if the picture is a field of a plate: the wells, and the fields of the open one. See **Plates** below |
| `notes` | Facts the interface discloses, as stable codes. The list is in section 4 |
| `masks` | Thresholds that are saved with the file, for the picture of this document only, or for the whole plate. Left out if there are none and the caller may not save any, if the file has no digest, and if the document would be over its limit with them. |
| `masks.saved` | A threshold is a stored number, and what lies above it is the mask. `render_mode` other than `mask` means that somebody has taken it away. Those of the first picture of a file, and those of a plate, have no `image`; those of another picture name its path there. Those of a plate are sent with every field, and count only where the channel is called as `channel_name` says. How they are saved is in section 6 |
| `preparing` | Is there while the server unpacks a series of which the first time points can be shown already: how many `times` those are, and the `progress` of the whole file, from 0 to 1. The document has to be asked for again, about once a second, until this is gone. Only then is it known that the file is not damaged |

A reader ignores a fact that it does not know. One that changes what the numbers mean needs a new
`version`.

`Cache-Control: no-store`, so that a revoked share or a new file version shows at once.

| Status | Meaning |
|---|---|
| `200` | The document |
| `202` | `{"status": "preparing", "progress": 0.42}` with `Retry-After`. The file is being unpacked, and nothing of it can be shown yet. `progress` runs from 0 to 1 and is left out while it is unknown |
| `400` | `semantics` has another value than the three |
| `401` | Not signed in |
| `404` | Unknown file, or not the caller's. Nothing tells the two apart. Also an unknown `image`, and a well without a picture |
| `415` | `{"error": "lens_unsupported", "reason": "…"}`. The interface uses the previous viewer |
| `422` | `{"error": "lens_unreadable", "reason": "…"}`. The file is broken, or preparing it failed |
| `500` | The stored file could not be read. The log says why |
| `503` | Too much is in memory at the moment. `Retry-After` says when to ask again |

If the picture is one of several in a file, the interface goes back to the one from before after a
`404`, a `415` or a `422`.

| Reason with `415` | |
|---|---|
| `disabled` | This format, the engine as a whole, or the cache a packed volume needs is switched off on this server |
| `format` | This kind of file is not presented yet. Also a store from the time before uploads had a digest, a NIfTI header whose samples are in a second file, a FreeSurfer file with values on a surface, a TIFF or the file of a microscope with a compression that the server does not read, an LSM file of 4 GiB or more, a file that has the name of a TIFF, LSM, PNG or JPEG and begins like none of them, an HDF5 file without a picture or whose first picture is packed in a way that the server does not read, and a picture with more than 4096 channels or more than 16,777,216 samples along an axis |
| `data_type` | Samples such as complex numbers, tensors in a FreeSurfer file, or numbers of 12 bits in a TIFF |
| `no_coarse_level` | The file has no level that is small enough to begin with, and is too large for one to be computed, or for its decoder. The limits are in section 3 |

| Reason with `422` | |
|---|---|
| `header` | The header of a NIfTI or FreeSurfer file is not valid |
| `truncated` | A NIfTI or FreeSurfer file ends before its samples do |
| `damaged` | The content is not valid, for example packed data that cannot be unpacked. Also a stored file that no longer has the size of the upload. A TIFF is not read as a whole: if only a strip or tile of it is damaged or cut off, the document is `200` and that part `422` |
| `metadata` | Metadata of a store is missing, or is not what OME-Zarr asks for |
| `too_large` | A metadata file or the document is over its limit |
| `preparing` | Writing the uncompressed copy failed, or the disk has no room for it |

**Limits.** 16 levels, 1 MiB for each metadata file, 4 MiB for the document. Of a longer
list only the first 16 levels are used, with the note `level:ignored:16`. A larger file is
`422`.

**Several pictures.** Some stores hold more than one: the series that bioformats2raw writes, or
the groups `0`, `1` and so on. The server puts them into `images`. If a TIFF has several, they are
in such groups too, with a `zarr.json` above them as bioformats2raw writes it.

**Plates.** A plate has wells in rows and columns. Each well has one field or more, and these are
the pictures. The document describes one field, and `ultra.plate` says where it lies:

```jsonc
{
  "plate": {
    "name": "Screen 7",
    "rows": ["A", "B"],
    "columns": ["1", "2", "3"],
    "wells": ["A/3", "B/1", "B/2", "B/3"],
    "acquisitions": [{ "id": "1601", "name": "Before" }, { "id": "1602" }],
    "fields": [
      { "path": "B/2/0", "acquisition": "1601" },
      { "path": "B/2/1", "acquisition": "1602" }
    ]
  }
}
```

| Field | Meaning |
|---|---|
| `rows`, `columns` | The names at the edges, each once. Some writers list them as they come, so names that are all numbers, or all one or two letters, are put in their order. Others keep that of the file. A name that only the path of a well has is added |
| `wells` | The paths of the wells that hold a picture, row by row: the name of the row, `/`, the name of the column. A well that was uploaded without a folder in it is not here. One that has got lost since then is, and is `422` when it is asked for |
| `acquisitions` | The times that the plate was under the microscope. An `id` is text, also where the file has a number |
| `fields` | The pictures of the open well, in the order of its metadata. Those that were not uploaded are left out |

Of the wells beside the open one nothing is read, because a plate may have 1536 of them. The path of
a well counts, and not its `rowIndex`, its `columnIndex` or the `field_count` of the plate: old
versions do not have them, and writers fill them in in different ways.

`image` may be the path of a field, `B/2/1`, or that of a well, `B/2`, which stands for its first
field. So does the path of a field that the well does not have: one can go to another well without
knowing its fields. Without `image` the field is in the middle of the wells that hold a picture. The
edge of a plate is often empty, and the contrast of all wells begins with the one that is seen
first. If it cannot be opened, the next one outwards is tried, up to 100 of them, and not after
4 MiB of metadata.

bioformats2raw also lists the fields as pictures of a file that holds several. The plate wins over
that list. A group with levels of its own is a picture, whatever it says about a plate.

## 2. The store

```
GET /v2/uploads/{id}/lens/store/{content}/{path}
```

`{content}` is the first 16 hex digits of the SHA-256 of `{source}:{presentation}`.
`{source}` is the digest the catalogue holds: of the file, or of the tree manifest for a
store of many files. For a file that is shown through a converted copy it is the digest of
the copy. `{presentation}` is a number in the server's code. It grows whenever
the server presents the same file in another way, such as with other chunks, because a
browser would otherwise combine old chunks with the new description. A request with
another `{content}` than the present one gets `404` with `X-Ultra-Lens: superseded`. So does
one for a file that is not shown any more, because somebody has switched its format off or its
copy is gone.

Since the content of a URL never changes, a response carries
`Cache-Control: private, max-age=604800, immutable`. Only while the server still unpacks the file it
is `no-store`: what comes from a file whose checksum has not been compared may be wrong, and nobody
is to keep it.

| Case | Response |
|---|---|
| The object exists | `200`, or `206` for a `Range` request, `application/octet-stream`, `X-Content-Type-Options: nosniff` |
| The store was uploaded without this chunk, or a TIFF without any plane of it | `404` with `X-Ultra-Lens: absent`, to be kept as long as a chunk. The chunk consists of the fill value |
| The file, or this part of it, cannot be decoded | `422`. If it is a part, the rest may be all right |
| Another `{content}`, or a file that is not shown any more | `404` with `X-Ultra-Lens: superseded`. The document has to be loaded again |
| The file was deleted, or is not shared with the caller any more | `404` with the reason in JSON |
| Not now | `503` with `Retry-After`: more than 256 MiB are in memory for chunks that are computed or sent |
| The server unpacks the file and has not come to this part yet | `503` with `Retry-After` and `X-Ultra-Lens: preparing`. It will be there, so the reader waits for as long as the server says so |
| Anything else | `401`, `416`, `429`, `5xx`. An error. It never turns into black pixels |

A server that says nothing for 30 seconds, before or in the middle of an answer, counts as a
problem of the server, and so does an answer that breaks off. A page (`text/html`) in place of
a chunk or a document comes from something on the way, such as a page to sign in. With any
status other than `401`, `403` and `404` it is a problem of the server and not of the file.

`502`, `504`, and `503` without `Retry-After` come from a proxy that does not reach the server, with
or without such a page. For the reader the connection is lost then: it asks again until the server is
back.

What arrives damaged, and a page with status `200`, is asked for once more with `cache: "reload"`,
because a browser keeps an answer whatever is in it.

A `404` without JSON comes from a server that does not know these addresses, such as an older
version that has been put back. For the reader that is the same as `superseded`, and if the document
gets such an answer, the interface opens the previous viewer.

The server ends an answer of which nobody takes 64 KiB within 30 seconds. A chunk on which it
has worked for more than 5 seconds it finishes even if nobody waits any more, two at a time and
each for up to two minutes, so that the next request finds it.

The difference between `absent` and an error matters: without it a missing permission or a
damaged upload would look like empty tissue. The server therefore answers
`absent` only if the list of files written at upload does not name the path. If the list
names it and the file is gone, or has another size than in the list, the answer is `500`. So it
is if a single file no longer has the size of the upload. One that is gone is `404`, as for every
other request about it. If other bytes stand in a file of the same size, the server does not notice.

`Range` accepts one range, `bytes=a-b` or `bytes=-n`. Everything else is `416`, such as
`bytes=a-` or several ranges, because no reader needs it. So is a range that begins beyond the
object. The answer has a text and `Content-Range: bytes */{size}`. A range that only ends beyond
the object is cut: this is how the reader asks for the first bytes of an object whose size it
does not know.

The reader uses ranges for the parts of a shard and for pieces of large Blosc chunks
([decision 16](adr/0016-pieces-of-chunks.md)). Parts of one object have addresses of their own:
the reader adds the range as a query, such as `0/c/0/0/0?bytes=a-b`, and the server ignores it.
Chromium lets only one request at a time use the cache entry of an address, so parts with a
common one would arrive one after the other. Answers that are not packed carry an `ETag`, because a
browser keeps a part only with one. It is the same for all objects, since an address never stands
for other content.

The server has no headers for other origins. If the interface comes from another one than the API,
whatever stands in front of the server has to add those that browsers ask for, with `X-Ultra-Lens`,
`Retry-After` and `X-Ultra-Frames` in `Access-Control-Expose-Headers`: without the first, empty
tissue looks like an error, and without the last, small pictures of stacks stand still. It should
add `Timing-Allow-Origin` as well. Without that the browser does not say which answers it had kept,
all of them count as sent, and the line looks faster than it is.

A TIFF may announce planes that it does not contain, for example because they are in another
file. In a chunk that has other planes their samples are 0.

A stored file is sent as it is. The chunks of a presented file are raw samples, so they
travel with `Content-Encoding: gzip` if the request accepts it and they get smaller. That
makes scans about half as large and masks 30 to 70 times smaller, at about 7 ms of the
server's time per MiB. The browser unpacks them itself. A request with `Range` gets the
samples as they are.

Every request is authorised against the caller, then the path is checked, then the file
is opened without following links. The same holds for paths that come from a file's
metadata and for `?image=`. A path that leaves the store is `404`, as is the list of files
the platform keeps in it (`.ultra/tree-manifest.json`).

## 3. How other files are presented

| File | Presented as |
|---|---|
| OME-Zarr | Itself |
| NIfTI, and the volumes of FreeSurfer, `.mgh` and `.mgz` | Zarr v3 with the dimensions `t c z y x`. Level 0 consists of byte ranges of the file, or of an uncompressed copy in the derivative cache if it is packed with gzip |
| TIFF, OME-TIFF | The same, unpacked from strips and tiles, with the levels that the file has |
| PNG, JPEG | The same. The file is decoded as a whole |
| Files of microscopes: CZI, LSM, ND2, LIF | The same as a TIFF. A plane is put together from the pieces that the file has of it, such as the tiles of a mosaic |
| HDF5, and the files of Imaris (`.ims`), which are HDF5 inside | The same. Each array that looks like a picture is one, and those that belong to one recording are put together, see below |
| Files that the platform converted: those of other microscopes, each that the server refuses of CZI, LSM, ND2, LIF, Imaris, TIFF, PNG and JPEG, and photos of more than 192 MiB | The copy, which is a TIFF. What is known about the original goes before what the copy says |
| Everything else | `415` |

Chunks are not compressed: they have the codec `bytes` and nothing else. The three channels of
a colour picture share a chunk. A chunk at the end of an axis may reach beyond it; the server
fills it up with zero bytes, and the reader ignores them.

What a file says of its channels is in `ultra.channels`. The server writes no `omero`: OME-Zarr asks
there for a `window` and a `color` of each channel, and nobody knows a good window without reading
all samples. The browser finds one in a part of them, by the rule in `picture.md`, "Automatic
window". Nor does the server say which channels are `active` at first: no such file says it, and the
reader has a rule for that.

### Chunks of level 0

A chunk has at most 1 MiB, and holds samples of one volume, or of the three of a colour picture:

- If a plane has at most 1 MiB: whole planes. One, or as many as fit into 256 KiB, but not
  more than the volume has. The first picture needs one plane and should not wait for others.
- Otherwise, NIfTI and FreeSurfer: one plane is cut into parts of whole rows,
  `parts = ceil(plane / 1 MiB)`, and each part has `min(ceil(rows / parts), floor(1 MiB / row))` rows.
  If even a row has more than 1 MiB, which NIfTI-2 allows, the row is cut.
- Otherwise, all others: tiles of 512 × 512, and smaller ones if those have more than 1 MiB. If
  the tiles or strips of the file are smaller than that, a tile is made of as many whole ones as
  fit.

### Chunks for slices across x and y

A slice across x or y has a line of each plane, so all of level 0 would have to be sent to cut one
from the chunks above. The store therefore has the samples of level 0 again in two more arrays. The
chunks of `across/x` have 8 × 256 × 256 samples along x, y and z, and those of `across/y`
256 × 8 × 256. They have fewer slices if those are more than 1 MiB, such as five of a colour picture
with 8 bits. The samples are the same, in the same byte order. These arrays are not levels, so
`multiscales` does not name them. The document does, and each of them only if all of this is true:

- The channels that are shown at first, which are up to three, have at least 32 MiB at a time point.
  Less than that is soon there as a whole, and then no slice waits for the server any more.
- There is more than one plane, and one slice of a chunk has no more than 1 MiB.
- What the server has to read for one slice has at most 4 GiB. What it has to unpack for one has at
  most 192 MiB, so that it can keep that until all chunks of the slice are cut from it. It can only
  unpack whole strips and tiles, with all the channels that are in them. In a packed TIFF a strip is
  as wide as the picture, and a slice across x needs all of them, so a large one has `across/y` at
  most.

The server does not keep what it has unpacked for long if many people look at other files. So the
chunks of a packed file are deep enough for a strip or tile to lie in four of them, and in a fifth
if it cannot be divided evenly. It may lie in more as long as no more than 1 MiB has to be unpacked
for each slice that somebody goes on. Deep chunks have fewer planes, so that they still have at most
1 MiB. If they would have to be deeper than 64 slices, the array is left out.

### Coarser levels

A file with levels of its own keeps them, except for labels. It does not say how they were made,
so they may be averages, and an average of labels is the label of something else. For labels, and
for any file without levels, the server computes them when a part of them is asked for, and
writes nothing down. If a file with levels is too large for that, labels get the levels of the
file, with the note `levels:unknown`. A level that cannot be read, for example because it is packed
in another way than the picture, or that has other channels, is left out, with the note
`pages:ignored`. If it was the only one, the file counts as one without levels.

- Each level is computed from level 0, by the rule in `picture.md`, "Coarser levels that we
  write". The axes shrink by 2 until the longest has at most 128 samples, or 512 if there is
  only one plane. A file that is as small as that has no other levels. An axis whose samples lie
  further apart waits until the others have caught up, whatever units the file uses for each.
- The document says so (`computed_from`). For a part of the smallest level the server reads the
  whole volume, so the reader does not wait for it to show a slice of level 0.
- There are two sets. `mean/1`, `mean/2` … are averages, `mode/1`, `mode/2` … have the most
  frequent value. The document names the second set for labels, and the first for everything
  else. `multiscales[].type` says which it is. The store holds both.
- In a volume a chunk is a box of about 128 × 128 × 32 samples, half as deep for 4 bytes and a
  quarter for 8. It has at most 1 MiB. Each axis is cut into as few parts as that allows, and
  these are as equal as they can be; only the last one may be shorter. If there is only one
  plane, the chunks are tiles of 512 × 512, and smaller ones if those have more than 1 MiB. They
  end where the reader's squares of 256 × 256 do, so each square comes out of one tile. The
  samples are little-endian.
- Each computed level states its scale and its translation, `spacing · (factor − 1) / 2`. So do the
  levels in the files of Imaris and BigDataViewer, which are averages. For the levels of a TIFF the
  server has only their sizes. It takes the whole number of samples that a sample most likely
  covers, and leaves the translation out.
- Samples with the no-data code, NaN and infinite numbers do not count. A block with values in
  less than half of its samples has none either.
- Whole numbers of 64 bits are averaged as floating-point numbers of 64 bits, so above 2^53 an
  average is right in its first 15 digits only. Level 0 and the levels for labels have the
  numbers of the file.
- The levels end earlier if a chunk would need more than 128 MiB to be computed. That happens
  only with labels, in volumes of about 1 GiB or more that are over 20 times as long as wide.

What is above one of these limits is `415` with `no_coarse_level`, unless there is a copy:

| What | At most |
|---|---|
| A volume, which is one channel at one time point, for its levels to be computed | 4 GiB, and 1 GiB for a packed TIFF or HDF5 array. A volume that is packed with gzip is unpacked into the derivative cache, and may have 4 GiB as well |
| The smallest level in a file | 512 MiB |
| A strip or tile that can only be unpacked as a whole. The pieces of an HDF5 array can hold several planes, which count as well | 128 MiB |
| All strips, tiles or pieces together from which a few rows of a computed level are made. For a stack with one strip per page those are several whole pages. For an HDF5 array the same holds for a chunk of level 0 | 128 MiB, because they would be unpacked again for the next rows |
| A PNG or JPEG when it is decoded | 320 MiB, and 448 MiB for all that its decoder needs. So a grey one with 8 bits may have 335 million pixels. A JPEG in colour may have 104 million if four of them share a colour, and 78 million if none do. If it is progressive, it may have 44 and 26 million. A PNG in colour may have 67 million, and 33 million with 16 bits. If it is turned by its Exif data, a grey one may have 234 million, and a PNG in colour 58 million, or 29 million with 16 bits |

If a TIFF holds several pictures and the first or the largest one is above a limit, the whole file
is refused. A label or an overview is never shown in place of the slide.

### NIfTI facts

- Byte order goes into the configuration of the `bytes` codec.
- Real number types of 8 to 64 bits are presented. Others are `415` with `data_type`.
- Dimension 5 is the channel axis, dimension 4 the time axis. More dimensions, if they are
  longer than 1, are `415` with `format`.
- A slope of 0 or a value that is not a number means that there is no scaling.
- Intent code 1002 means `labels`.
- `cal_min` and `cal_max` are the display window if `cal_max` is the larger one.
- The affine comes from the sform, else the qform, else the voxel sizes, with the note.
- The size computed from the header must fit into the file. Products are computed with an
  overflow check. A file that is too short is `422`.

### FreeSurfer facts

- The header has 284 bytes, and all numbers in the file are big-endian. The last byte of the version
  has to be 1. Newer programs use the one before it for something else.
- Types 0, 1, 3, 4 and 10 are presented: `uint8`, `int32`, `float32`, `int16` and `uint16`. Others
  are `415` with `data_type`.
- The frames are the time axis. What follows the samples begins with the time between two of them, in
  milliseconds. Without it the steps have no length.
- The affine is the one that FreeSurfer calls vox2ras, in millimetres and in the directions of a
  patient: the direction of each axis times the distance of its samples, so placed that the sample
  with the index `size / 2` lies at the centre in the header. If the flag for it is not above 0, or
  if it makes no sense, the document has no `space`. FreeSurfer and nibabel then each assume a
  direction, and not the same one.
- A file holds labels if a table with their names and colours follows the samples, or if it has whole
  numbers and one of the names that FreeSurfer gives to such files: `aseg`, `aparc`, `wmparc`, `ribbon`,
  `samseg`, `synthseg`, or a word that ends in `labels` or `nuclei`. The table itself is not sent.
- A file in which only one axis has more than one sample holds values on a surface and no picture:
  `415` with `format`.

### Packed volumes

Compression is recognised by the first two bytes, not by the name. The header says how
many bytes there must be, and no more are written down, except for up to 1 MiB of what follows the
samples in a FreeSurfer file. gzip compares its checksum only at the end of its data, so what follows
the last sample is unpacked too and thrown away, up to 1 GiB. With more than that the file counts as
damaged. After the end there may be anything.

One file is unpacked once at a time, and at most two files at the same time. The document waits up to
two seconds for the whole copy. After half a second the first time point of a NIfTI series is enough,
and then the answer is `200` with `preparing`. If there is neither, it is `202`. A chunk is sent as soon
as everything that it is made of has been unpacked. Coarser levels never mix time points, so they are
there as early as level 0. In a file with several channels, which lie one after the other, a time point
is there once the last channel has it. A single volume is not shown before all of it is there: people
look at its middle first, which takes half of the time at best, and the other directions would have
holes until the end. If the checksum turns out to be wrong, every answer about the file is `422`. A
failure is remembered for a minute, and whoever asks after that has the file tried again.

If the cache is switched off (`ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE=0`), a packed volume is `415` with
`disabled`. The previous viewer uses the same copy of a NIfTI file.

All copies together may take as many bytes as `ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE_MAX_BYTES` says,
or, if nobody has set it, a quarter of what would be free on the disk without them. Those that nobody
has used for the longest time go first, and none that was used within the last hour. Whoever reads a
copy that goes can finish. The next one who asks has it written again, which is `202` or `503` as at
the first time. A new copy leaves 1 GiB free for everything else. If it cannot, the document is `422`
with `preparing`.

### TIFF, PNG and JPEG facts

- Which of the three a file is, its first bytes decide, because names are often wrong. One that
  begins like none of them is treated like any other kind of file that the server does not know.
- A page of a TIFF is a coarser level of a picture before it if it is marked as one, by bit 0 of tag
  254 or a 2 in tag 255, and if a sample of it covers a whole number of samples of the picture. Many
  programs leave the mark out. So a page without it may be a level too, if a sample covers two to
  four of the next finer level along each side, and if the page does not say that it is one of its
  own: by bit 1 of tag 254, a 3 in tag 255 or a page number in tag 297. Then the samples decide. At
  eight places with some structure, spread over the page and over up to four slices, 16 × 16 samples
  are held against those that they would stand for. The page is a level if they are the averages of
  these, or single ones of them, up to three tenths of the structure, and as bright. It is a picture
  of its own if they differ by six tenths or more, and if no more than six in ten lie between the
  lowest and the highest that they would stand for. If the samples do not tell, because there is too
  little structure or because more than 64 MiB would have to be unpacked, the form does: the page is
  a level if all pages are in tiles, and if each lies directly behind the next finer page of its
  slice where there are several. An array that tifffile describes is a level only if it has the mark
  or if the samples say so. If the picture has several slices, each needs a level of its own. Every
  other page is a slice, or a picture of its own, whatever its size.
- Somebody may have drawn on a smaller copy, such as a scale bar, and as a level that page could not
  be opened any more. So if the samples speak for a level and the form does not, all of the page is
  searched, in every slice. It is a picture of its own if eight or more samples of a place of 16 ×
  16 are darker or brighter than everything that they and their neighbours would stand for, by more
  than a quarter of the range of that and a quarter of the structure. A search may use three
  quarters of what is left of the 64 MiB, so that something remains for the next level. If the
  larger pages of all slices have more than about 36 MB together, or 19 if they are packed, that is
  too little. Then some bands of rows are left out, spread over all slices, and what is drawn there
  is not noticed. Nor is what is drawn on a page in tiles that has the form of a level.
- A mask, which has bit 2 of tag 254 or a 4 in tag 262, only says which pixels of a page before it are
  to be shown. It is neither a slice nor a picture, and is left out with the note `pages:ignored`. If
  the first page has that mark as well, it means something else in this file, and no page is left out
  for it. Nor is one that a description of the file names as part of a picture. A page behind such a
  mask is a level of it only if it has the mark as well.
- The coarser levels of a page may also lie in directories below it (tag 330). There they need no
  mark, but one that is marked as a mask is a level only if the page is a mask as well.
- If one image in a description in OME-XML contradicts the pages, all of the description is left out,
  with the note `metadata:ignored`. Somebody may have taken pages out of the file, and then nobody
  knows which image the others belong to.
- Some programs write the whole path of a file where a picture or a channel has its name. Only
  the last part of it is sent, not the folders of the computer on which the file was made.
- An axis that nobody has named is `z`. Of two such axes the first is `c`.
- What ImageJ writes counts as well: the range in which a channel is shown is its `window`, and
  distances in pixels give the proportions of a stack, without a unit. ImageJ says nothing about
  planes that are exactly one unit apart, so where it says nothing they are. Within a plane it gives
  the resolution of the page. If that is for an inch and the text says centimetres, or the other way
  round, the resolution is right: a program that saves the file again leaves the text. ImageJ takes
  the inch from any picture with dots per inch, so what is in inches counts only if the pixels are
  finer than 10 µm, as in the next point. Otherwise it is left out, with a note. This includes the
  distance of the slices, which is in inches for the same reason. It takes the centimetre in the same
  way, but there people measure as well. So what is in centimetres is left out only if it is a number
  of dots that is common in an inch, such as 72, 96 or 300. Beside any other unit, a
  resolution that a print may have, which is one from 72 to 2540 dots in an inch, is left out with
  the same note. So are distances on a map, or in a unit that nobody knows.
- Three channels of 8 bits may be a photo that does not say so, and a photo has no window. If ImageJ
  has another range than 0 to 255 for one of them, somebody has set their contrast. Then `semantics`
  is `intensity`.
- The resolution of a page is mostly about paper, and often made up. Where no description gives a
  distance, it counts if it is finer than 10 µm, because nothing is printed like that. Otherwise it
  is left out, without a note. It does not count either if a description is for a page of another
  size, or gives a unit that nobody knows: programs that make a picture smaller mostly leave both as
  they were.
- The Python library tifffile calls the planes of an array channels if it writes them for ImageJ and
  is not told what they are. They become `z`, with a note, if there are more than the seven that
  ImageJ can merge into one picture, if the file says how far they lie apart, if it counts no slices
  or time points beside them, and if nobody has shown them in colours, or given one of them a name,
  a palette or a range of its own.
- The scanners of Aperio write the distance into their description, as `MPP`. It is that of the slide.
  So it does not count for an overview, or if the page has another size than the description says.
- FluoView, a program for microscopes of Olympus, lists the axes in a tag of its own, 34361: first
  the two of a page, then the one that grows with every page, and so on, each with a distance and
  its unit. If the list does not fit the pages, or has an axis that is none of `z`, `c` and `t`,
  such as places of the stage, the pages follow each other as `z`, with the note `metadata:ignored`.
- A plane that a TIFF names but does not hold is 0.
- In some scans 0 is white. Their samples stay as they are, and their channels are marked with
  `"inverted": true`.
- A straight line in the calibration of ImageJ becomes `slope`, `intercept` and `unit`. ImageJ
  uses one for 16-bit samples with a sign too, which it stores without the sign. The line that GDAL,
  a library for maps, writes into a file becomes the same, if the picture has one page beside its
  coarser levels and the line is that of all channels. Anything else only gets a note, such as the
  square roots that scanners for gels store.
- A palette is replaced by its colours, on each page by those of its own. In a TIFF there are two
  exceptions, because numbers are worth more than the colours they were last shown in. A palette
  that goes from black to one colour in even steps, as ImageJ writes it, only gives the channel
  this colour; if it goes the other way, the channel is marked as inverted too. And with several
  channels, or if such palettes differ from plane to plane, they are left out, with a note. So is
  every palette if a description puts pages with and without one together. Bio-Formats writes such
  files.
- Where a PNG is transparent, it is laid over white. In a TIFF the opacity is left out, with a
  note. A fourth sample beside three colours counts as that if the file says so, or says nothing
  about it. One beside a grey counts only if the file says so. Otherwise it is a channel.
- Floating-point numbers of 16 bits in a TIFF are sent as ones of 32 bits, which hold each of them
  exactly. The limits above count the size that is sent.
- Pixels of a JPEG that share their colours get them mixed from the nearest two, across and down,
  as in libjpeg. It makes no difference whether the JPEG is a file or a tile in a TIFF.
- A photo is turned the way its Exif data says. In a PNG only the chunk `eXIf` before the samples
  counts, and the first one if there are several, as in browsers.

### Videos

A video has the shape `[t, 3, 1, y, x]`, of 8 bits. Its time points are the pictures that a player
shows, in their order, and its rows and columns those of the upright picture. An edit list that
leaves out a part of the film leaves out its pictures. If the pixels are not square, x has another
sample distance than y.

The server has no decoder for videos, and nearly every browser has one, mostly in its hardware. So
here the server hands out the file, and the reader makes the chunks:

```jsonc
"ultra": {
  "video": {
    // For the VideoDecoder of WebCodecs. `config` is its `description`, in base64, and left out if the
    // file has none.
    "codec": "avc1.64001f", "config": "AWQAH//hABpnZAAf…",
    // A decoded picture. Turned to the right by 90 degrees so many times, it is upright.
    "width": 1920, "height": 1080, "turned": 1,
    // How much red and blue are of the brightness, and whether black is 0 and white 255 in the file.
    "red": 0.2126, "blue": 0.0722, "full": false,
    "index": "video/index", "parts": "video/parts/", "part_bytes": 262144, "bytes": 73400320
  }
}
```

| Path in the store | Content |
|---|---|
| `video/index` | 16 bytes for each picture of the file, in the order in which they are decoded, all of them little-endian: its place in the file (8 bytes), its size (4 bytes), and its time point (4 bytes, signed). The highest bit of the size means that a decoder can begin with it. The time point is -1 for a picture that is decoded but not shown. If such a one has that bit, everything after it can be shown without what is before it |
| `video/parts/{n}` | The file from byte `n · part_bytes` on, as it was uploaded. All have `part_bytes` but the last one |

Parts have addresses of their own because a browser keeps them like chunks. With ranges of one
address it would fetch them one after the other.

The chunks have the paths and the content that a stored array with this metadata would have, so
everything behind the reader takes a video for any other picture. Its levels have the sizes of
**Coarser levels** and are averages. How they and the colours are computed is in
[`picture.md`](picture.md), "Videos". A request for such a chunk to the server is `404`
without `absent`: it is no empty tissue, only something that the server cannot make.

| Refused with `415` | |
|---|---|
| `data_type` | More than 8 bits for a colour, or colours for a bright screen (HDR). Browsers give nobody the samples of the first, and the second would look dull |
| `format` | A container other than MP4, MOV, WebM, Matroska and AVI. A codec that no browser has. Colours that are written in a way that is not read, such as RGB in H.264. A film of several files, or one without pictures |

Some microscopes write AVI or MOV files whose pictures are plain samples, or a JPEG or PNG each. No
browser plays those. The server makes their chunks as those of every other file, without `video`.

Whether the browser of the user has a decoder for `codec` only this browser knows. If it has none,
the interface shows the plain player.

### Facts from microscopes

- Whatever lies apart is a picture of its own, with the name that the file has for it: the positions of
  the stage in an ND2 file, the scenes, views, rotations, illuminations, phases and blocks of a CZI file,
  the images of a LIF file with the folders that they are in, and the positions of an LSM file. The tiles
  of a scan are put together only in a CZI file. LIF and LSM do not say well enough how they lie, so
  there each is a picture.
- Of tiles that lie on each other the one with the highest number is on top, as in the programs of Zeiss.
  Where no tile is, the samples are 0.
- A coarser level of a CZI file is used if it has all of the picture. It has picked samples and no
  averages, so `multiscales[].type` does not say how it was made.
- Planes that a file counts and does not have are absent, which happens if a recording was stopped.
- Channels have the names and colours of the file, but no `window`. These programs store how a channel
  was shown last, and the browser finds a range that fits what is in it.
- The distances are those that were measured. An ND2 file says whether its pixels were calibrated. If
  they were not, there is no distance.
- An LSM file is a TIFF with a header of its own. Without that name it is opened as a TIFF, and shown in
  the same way.
- What the server does not read has the reason `format`: pieces that are packed as JPEG, JPEG XR or LZW,
  as many scans of slides are, a CZI file in several parts, an ND2 file of a version before 3, one with
  lossy frames or from a camera for colours, and any axis that is not known. The converted copy is shown
  for these. If that is about one picture in a LIF file, it is left out with the note `pages:ignored`,
  unless it is the largest one.

### Facts from HDF5

HDF5 is a box for arrays with names, in groups like folders. Mostly nothing says which of them are
pictures, so the server goes by their shapes and names. The rules are close to those of the previous
viewer (`imaging/hdf5.py`), so both begin with the same picture. Tables, which that one draws as
well, are none here:

- **Imaris and BigDataViewer** cut a recording into many arrays, see the next part.
- **DREAM.3D**, a program for the structure of materials, writes the grid of its samples down
  (`_SIMPL_GEOMETRY`). The pictures are the arrays for its cells, with one or several numbers in
  each. Of several grids the largest one with such arrays counts. Colours of an inverse pole figure
  are shown first, else the grains, a confidence, the quality of the pattern, or the first array.
  The spacing of the grid is used without a unit, because the file gives none.
- **Maps of diffraction cameras** (EBSD) from EDAX and Oxford Instruments are lists with one to four
  numbers for each point. How long the rows are and how far the points lie apart, in micrometres, is
  in the group `Header` beside the group `Data`. The maps are shown before the other arrays in the
  file, and first the one with the quality of the patterns or the contrast of the bands. If the
  points are no rectangle, as in a hexagonal grid, the lists are no pictures. Nor are those in files
  of Bruker, where the points can be in any order.
- **Any other file** has a picture in each array of numbers with 2 axes that is at least 64 long and
  wide and not more than 8 times as long as wide; with 3 axes, `z y x`, or `y x c` if the last one
  has 3 or 4 and the others more; and with 4 axes, `z y x c`, if the last one has at most 4. What
  has more axes is not shown, because nobody knows what they are. An edge is at least 8 long. The
  array with the most numbers is shown first.
- **Names for the axes** go before that. If each axis has one, and they are `t` or `time`, `c`,
  `channel` or `channels`, `z`, `y` and `x`, an array may have them in any order and be of any size.
  Without `y` and `x`, or if a name is there twice or is another one, none of them counts. The names
  are in `DIMENSION_LABELS`, which is a part of HDF5, or in `axistags`, which ilastik and vigra
  write. The latter also have the step along each axis, and `axis_units` has the units. Without a
  unit the steps only say how the axes compare. `element_size_um` goes before them, and has the
  steps along `z`, `y` and `x` in micrometres, whether there are names or not.
- **The marks of "HDF5 Image and Palette"** go before that: they make an array of any size a
  picture, say which axis is the channels (`INTERLACE_MODE`), and have a palette. One that is meant
  to be mirrored or turned has the note `orientation:ignored`.

And of each array:

- Three channels of 8 or 16 bits without a sign are colours. A fourth is left out, with the note
  `channel:alpha-ignored`. If the file calls the axis channels, only three of 8 bits are colours,
  and all others are shown as channels: those of microscopes mostly have more bits. Angles of Euler
  and quaternions have the names of their parts as channels.
- Numbers are labels if the file calls them so, by names for its values, as true and false, or with
  the `display_mode` that ilastik has for `random-colortable` and `binary-mask`, or if a word in the
  name of the array is usual for them or ends like that, as in `FeatureIds`, `Phases` or `cellmask`.
  The previous viewer looks for these words inside others as well, and takes lipids for ids. Whole
  numbers of 16 bits and more are labels as well if there are few different ones in the middle of
  the array and most have a neighbour that is equal. Those with 8 bits are not looked at: a photo
  can have areas like that.
- What the numbers are measured in is sent if an attribute with the name `unit` or `units` says it.
- Floating-point numbers of 16 bits are sent with 32 bits, and numbers in the order of other
  computers are turned round.
- Pieces can be packed with deflate, SZIP, LZF, LZ4, Zstandard and Blosc, as numbers with few bits
  (`scaleoffset`), and with their bytes or their bits sorted (`shuffle`, bitshuffle). Their
  checksums are compared (`fletcher32`). An array that is packed in another way, such as with Blosc2
  or ZFP, or whose numbers are in other arrays or files, is left out with the note `pages:ignored`,
  unless it is the first one. The note is also there if a file has more than 512 pictures, and if it
  has more than 4,000 objects, or 512 in a group: nobody looks for pictures behind those.

There can be hundreds of arrays, so the list of the pictures is made from what the file says about
them. An array itself is looked into when somebody opens it, and only the first one before `/viewer`
answers. So a damaged one can be in the list. It is `422` with `damaged` when somebody asks for it.

There is no converted copy of an HDF5 file, but there is one of an Imaris file. The tables of single
cells, `.h5ad` and `.loom`, are left to the previous viewer.

### Facts from Imaris and BigDataViewer

Both write HDF5 files for large recordings, and BigDataViewer, a part of Fiji, does so for many
light-sheet microscopes. Each channel or view has an array of its own at each time point, and that
in several sizes. The names of the groups say which there are. The server puts them together, and
looks at an array when somebody wants to see a part of it: there can be thousands. The levels are
those in the file.

- An array that is not there has the samples 0. Imaris leaves out a channel without samples, and
  BigDataViewer a view that was not recorded. One that has other numbers than the first or is too
  small is `422`, and so are only the chunks with its samples.
- A recording of Imaris is one picture. Its arrays can be larger than the image, which says its own
  size. Channels have the names and colours of the file, and the range that they are shown with,
  unless that has all the numbers that there can be. The distances come from the ends of the image,
  and the time between two time points from the first and the last. If a file has several images,
  only the first is shown, with the note `pages:ignored`. If its channels have different numbers, it
  is refused.
- In a file of BigDataViewer each view is a picture. A view can be a channel, an angle or a place.
  Which it is, and how far the samples lie apart, is only in the `.xml` file beside it, which the
  server does not have. The time points are those in the file, in the order of their numbers. Whole
  numbers of 16 bits have no sign, even if the type says so, unless the file gives them one in
  `dataType`: that is how older versions of the program write and read them. A view without samples
  at the first time point is left out, with the note `pages:ignored`.

### Converted copies

The platform writes a manifest next to each copy, with the digests of both files, the shape,
the number type, the names of the channels and the distances. A copy is used only if both
digests are right and it has the shape and the number type of the original. The files of `.czi`,
`.nd2`, `.lif`, `.dv` and `.r3d` also have to be converted by the reader made for them.

The copy is also shown in place of a TIFF, PNG, JPEG, Imaris file or the file of a microscope that
is refused. If there is none, or it is refused too, the answer says why the file is. If the file is
damaged, the copy has the note `file:damaged`, because the program that writes it may have filled up
what is missing.

A PNG or JPEG of more than 192 MiB, when it is decoded, is shown through its copy as well if it has
one with the same shape and number type. Of two such photos only one fits into the cache, so the
copy, which has tiles, is faster as soon as two people look. The photo is not decoded then, so
nobody learns whether it is damaged. The addresses of the photo stay valid for those who opened it
before its copy was ready. The photo itself is shown if nobody knows whether its copy has the same
samples: it is turned by its Exif data, or has a palette, numbers of fewer than 8 bits or pixels that
are not opaque.

Most TIFFs that are refused are only cut or packed in a way that the server does not read. It still
knows what they say about themselves, and all facts come from there: what the samples stand for, the
distances, the names and the notes. Such a copy also needs the shape, the number type and the colour
of 0 that the server has found in the file itself. Where the server shows channels as depth, they
may still be channels in the copy, and are shown as depth all the same, unless there are more than
4,096. Formats such as `.svs` are
TIFFs inside. Their facts come from the file as well, if the server finds a picture like the copy in it.

The facts are those of the manifest if the server cannot tell what is in a file, or if the file has
several pictures that are like the copy. The platform takes the resolution of a print for a distance,
so of a TIFF, PNG or JPEG only what is finer than 10 µm counts there too.

The program that writes a copy gives the channels colours that the original does not have, so
these are left out until the manifest has the right ones. The levels of a copy are averages, so
`multiscales[].type` says that, and each level has its translation.

## 4. Notes

| Code | Meaning for the interface |
|---|---|
| `space:sform`, `space:qform`, `space:pixdim` | Where a NIfTI affine came from. The last one has no orientation |
| `space:none` | No physical size. Lengths are shown in samples |
| `space:ignored` | A file gives distances in a way that is not read, such as those on a map, in a unit that nobody knows, or by a resolution that may be that of a print |
| `levels:assumed` | The file does not say where coarser levels lie |
| `levels:unknown` | The coarser levels of these labels are those of the file, and nobody knows how they were made. They may have labels that the file does not have |
| `values:converted` | Samples were converted to 32 bits with a loss: to floating-point numbers, or labels of 64 bits to whole numbers |
| `values:calibration-ignored` | A TIFF says what its samples stand for in a way that is not read, such as a curve or square roots, or something else for each channel. They are shown as they are stored |
| `transform:ignored:{type}` | A coordinate transform the reader does not apply |
| `axis:as-channels` | An axis of unknown meaning is shown as channels |
| `axis:as-depth` | What a TIFF calls channels is shown as depth |
| `level:ignored:{n}` | Level `n` is missing or does not match level 0. Loading is slower without it |
| `levels:averages` | The coarser levels are averages. Averages of labels are no labels, so only level 0 is used |
| `space:assumed:{axis}` | The file gives no unit for the distance along `z`, `y` or `x`. If that distance is 1, the samples are drawn as close as along the finest other axis. Any other number is taken in the unit of the others. The interface reads and measures no length along this axis |
| `metadata:ignored` | The description in a TIFF contradicts its pages, or has an axis that is not read. It was left out, as a whole or in part. Or the description of a CZI file cannot be read at all |
| `planes:elsewhere` | Some planes of a TIFF are in other files. They are shown as 0 |
| `planes:missing` | The description in a TIFF does not say where some planes are. They are shown as 0 |
| `pages:ignored` | Some pages of a TIFF cannot be read, are too large, or only say where others are transparent, and were left out. Or pictures in the file of a microscope or in an HDF5 file cannot be read, are too large, or are too many |
| `photometric:palette-ignored` | The numbers in a TIFF are shown, and not the colours that its palettes have for them |
| `channel:alpha-ignored` | How opaque the pixels of a TIFF or of an HDF5 array are was left out |
| `orientation:ignored` | A TIFF or an HDF5 array is meant to be turned or mirrored, and is shown as it is stored |
| `alpha:over-white` | Where a PNG is transparent, white is shown |
| `file:converted` | The platform's copy is shown, not the file itself. The stored numbers are the same |
| `file:damaged` | The file itself is damaged. Parts of it may be missing in the copy that is shown |
| `scene:{n}/{count}` | The file holds several pictures, of which the copy has number `n` |

The reader adds the ones it finds itself. An unknown code is shown as it is.

## 5. Which viewer opens a file

`GET /v2/uploads/{id}/viewer`, which the interface asks first, carries

```jsonc
"lens": { "supported": true, "format": "ome-zarr" }
"lens": { "supported": false, "reason": "format" }
```

with `disabled` or `format`, the reasons of the `415` answer that the name and the type of the
file, its first bytes and a copy tell. So the document can still refuse a file for which `/viewer`
said yes. Only an HDF5 file is looked through at once, because its name does not tell whether there is
a picture in it. Its reason can also be another one from the lists in section 1. `format` is
`ome-zarr`, `nifti`, `freesurfer`, `tiff`, `png`, `jpeg`, `czi`, `lsm`, `nd2`, `lif`, `ims`, `hdf5`,
`video` or `converted`. A video also has `has_sound`, if there is something to hear: the engine is
silent, so the interface begins with the plain player then. A name does not tell it, because it can be
wrong or changed. A store is a folder, which `GET /v2/resources/{id}/download` sends as one ZIP file,
so there the interface says "Download as zip". Without the field, with `false`, or after such a refusal
the interface opens the previous viewer. An HDF5 file has more in it than pictures, and the interface
shows the rest beside them with the parts of the previous viewer.

If the engine opens files of this kind and the previous viewer fails, `/viewer` answers `200` with
that viewer's "unsupported" description plus this field, instead of an error. The `message` in it
is shown if the engine refuses the file as well. It says what is wrong with the file, or only that
the server could not open it if a service failed.

The rest of the answer is for the previous viewer, which shows many files through a converted copy.
Who needs this copy says `?copy=`:

| Parameter | Meaning |
|---|---|
| none | The file is to be shown in the previous viewer, or nobody knows yet where. A copy is made if that viewer needs one and there is none |
| `copy=optional` | The engine will do. If it needs no copy, and the settings below say that then none is made, `lens` has `"only": true`. The rest of the answer then says how large the picture is and not more, so the previous viewer has to ask again without the parameter. With `"decodable": false` it could not show the file |
| `copy=awaited` | The same question again, to learn whether the copy is ready. It is not asked for another time |

As long as the previous viewer has nothing to show, but a copy can be expected, the answer has
`"decodable": false` and `preparing`. With `"previous"` that viewer will show the copy. With
`"lens"` only the engine can, because the image service cannot decode the file, and nobody can tell
the previous viewer whether the copy has everything that is in it. The interface asks again after 1,
2, 4 and 8 seconds, and from then on every 15 seconds, unless the engine shows the file itself and
nobody has chosen the previous viewer. Whoever makes the copies can give up without a word. So after
about ten minutes the interface says that this takes long, and lets people ask for the copy once
more. Without `preparing` there is nothing to wait for: a copy was tried and could not be made, or
there is one that this viewer cannot use.

Only the image service knows whether it can decode a file of Imaris, and it is asked when somebody
wants to see one in the previous viewer. So `copy=optional` says that this viewer can show the
file, and the answer without the parameter can still say that it cannot.

Three settings of the control plane decide:

| Setting | Meaning | Default |
|---|---|---|
| `ULTRA_CONTROL_LENS_ENGINE_ENABLED` | The engine as a whole | `false` |
| `ULTRA_CONTROL_LENS_ENGINE_FORMATS` | Formats it opens, separated by commas | `ome-zarr,nifti,freesurfer,tiff,png,jpeg,czi,lsm,nd2,lif,ims,hdf5,video,converted` |
| `ULTRA_CONTROL_LENS_ENGINE_REPLACES_COPIES` | No copy is made of a file that the engine opens itself, until somebody wants to see it in the previous viewer | `false` |

Taking a format out of the list is the way back if something is wrong with it. Pages that show such
a file at that time learn it with the next chunk that they ask for (`superseded`), and the document
then leads them to the previous viewer, or in the case of `czi`, `lsm`, `nd2`, `lif` and `ims` to
the converted copy if there is one. `converted` stands for all copies: of files that the server does
not read itself, and of those in the other formats that it refuses. A name in the list that stands
for nothing is named in the log at the start.

If the server does not know the format of a file, it reads the file and its copy once, at the
first request, to compare their digests.

## 6. Saving a threshold

```
PATCH /v2/resources/{id}
```

```jsonc
{
  "metadata": {
    "ultra_viewer_calibration_v1": {
      "version": 1,
      "source_sha256": "b5bb9d8014a0f9b1d61e21e796d78dccdf1352f23cd32812f4850b878ae4944c",
      "selections": {
        // As in `masks.saved`, with `expected_revision` in place of `revision`.
        "c0:t0": { "channel": 0, "t": 0, "render_mode": "mask", "expected_revision": 3 }
      }
    }
  }
}
```

Both viewers read and write it. An entry is about one channel at one time point of one picture. Its key is
`c{channel}:t{time}` for the first picture of a file, and `c{channel}:t{time}:{image}` for another one,
whose path is in its field `image`, too. The wells of a plate are there to be compared, so an entry
holds for all of its fields and names none. But its fields may be of several stainings, each with
other channels at the same places. So the key is `c{channel}:t{time}:{channel_name}` there, if the
channel has a name, and the entry holds only where the channel has that one. The server leaves this
to whoever reads the document, because it does not read the names of an OME-Zarr store itself.

A patch names the entries that it changes, all of the same picture, and the others stay as they are.
The server checks them against that picture: its channels, time points and type. In a plate it takes
the field that the last time point of the patch is from.

| Field | Meaning |
|---|---|
| `channel`, `t` | Counted from 0, as in the document. What is saved for a time point holds until the next one that has an entry, and the first one holds for those before it, too. The previous viewer shows it at its own time point only |
| `image` | The path of the picture, as in `images`. Left out for the first picture of a file, and in a plate |
| `channel_name` | Only in a plate: what the channel is called, without the spaces around it. Left out if it has no name |
| `render_mode` | `mask`, or `auto` once somebody has taken it away. The previous viewer also saves `intensity` |
| `threshold_value` | A stored number. For whole numbers the server rounds it down and limits it to the range of the type, from one below its smallest number, so that everything can lie above. For floats it takes the nearest number that the type has |
| `threshold_method` | `otsu-256-v1` if the value is that of `threshold_provenance`, else `manual` |
| `threshold_foreground` | Always `above` |
| `threshold_provenance` | Otsu's threshold at this time point, and which samples it is from. It is there for a threshold that was set by hand, too. `sampling_algorithm` is `scalar-profile-otsu-256-v1` for the samples that both viewers take, and `lens-otsu-256-v1` for those that the engine takes where these would be too much to load. In a plate, `image` is the path of the field that they are from |
| `expected_revision` | Sent only: the `revision` that the caller has seen, 0 if there was none. One more is stored as `revision` |

| Status | Meaning |
|---|---|
| `200` | Saved. The resource in the answer has all entries as they are now |
| `400` | An entry is not valid: an unknown field, a channel, time point or picture that the file does not have, another digest than the file's |
| `404` | Unknown file, or one of somebody else. Whoever only has a share of it may not change it |
| `409` | Somebody else has saved this entry meanwhile, or the file was replaced |
| `422` | Neither the engine nor the previous viewer can show this file as a mask |
| `503` | The file is being prepared, or too much is in memory. `Retry-After` says when to ask again |

What is saved belongs to the content of a file. Once a file has another digest, its old entries are no
longer sent, and the next one that is saved takes their place.

## 7. Small pictures in lists

`GET /v2/resources/{id}/thumbnail` answers with a PNG of at most 512 × 512 pixels. The address in the
list has parameters that change whenever the picture does, and has to be used as it is. The server
draws a file that the engine opens itself, unless the image service or the NGFF service does:

- It shows the first picture of the file, and the slice in the middle across the axis with which the
  engine begins, at the first time point. If there is nothing to see in it, the server tries those
  at 3/4 and 1/4. If there is nothing in these either, it shows the one in the middle.
- It shows the first three channels that have a colour.
- If the file says what is black and what is brightest, that holds. Otherwise it follows from this
  slice alone, and one in 2,000 samples may lie beyond each of the two. The engine looks at the whole
  file, and in more ways.

A resource whose `thumbnail_interaction` is `frames` has more of them. `frame=0` is the first slice
or, if there is only one, the first time point. Every answer says in the header `X-Ultra-Frames` how
many there are: as many as the file has, also if the picture is made from a level with fewer slices.
There is one alone if the engine begins across x or y. All frames are as bright as the picture
without the parameter. A number that is too large is `422`.

A list says `has_thumbnail` without looking into any file, since it can have hundreds of them. So it
says it of a damaged file as well, and of an HDF5 file with nothing but tables. Whoever asks for that
small picture gets `415`.
