# 19. The browser decodes videos, and everything else is ours

Accepted, 2026-12-28

## Context

A recording from a microscope, a camera trap or a screen is a time series, but Lens did not open it:
the page gave every video to the plain player. There nobody can go to picture 1,834, step back by one,
read a value, measure a length or save exactly what is on screen.

A video keeps most pictures as the difference from others. To show one, a decoder begins with the last
**key** before it and goes through all in between. Keys are often 250 pictures apart. So neither a
picture nor a piece of one can be fetched alone, as a chunk can, and the server has no decoder for
videos. Nearly every browser has one, mostly in its hardware, and since WebCodecs a page can use it
picture by picture.

## Decision

- **To everything but its maker a video is an array**, `[t, 3, 1, y, x]` with 8 bits and computed
  levels ([`wire.md`](../wire.md), "Videos"). Slices, contrast, values, measuring and saving need not
  know about it. The planner knows one thing, that it is a film, for the reasons below.
- **The server reads the container and hands out the file.** Go code of our own
  (`backend/controlplane/internal/video`) finds the pictures in MP4, MOV, WebM, Matroska and AVI: where
  each is, when it is shown, which are keys, which way is up. It decodes nothing. The file goes out as
  it is, in parts of 256 KiB that a browser can keep.
- **`lens-video` decides, the page does.** This crate has no network, clock or decoder in it. It is
  asked for chunks, and says which part to fetch and which picture to decode. `engine/film.ts` in the
  page has the decoder and carries that out. So sessions with a decoder that is slow, keeps pictures
  back, breaks or is taken away are tested without a browser.
- **One decoder for all requests**, and one worker that reads a video alone. Several would share the same
  hardware, and phones have few. It goes on from where it is while that leads to what is wanted, and
  begins anew only if it does not. What it passes on the way is kept.
- **It gets no more pictures than there is room for.** Decoded, one of 3840 × 2160 has 12 MB, and a phone
  has room for two. So the decoder gets one after the other, and more only if it gives none away without.
  What was shown last stays until somebody looks at another picture.
- **Nobody waits for a decoder that does nothing.** After ten seconds it counts as broken, and the next one
  does without the hardware. One that the browser takes away comes back, after pauses of up to five
  seconds. One that goes through thousands of pictures for a jump says so every five seconds, or the
  renderer would take the silence for a failure.
- **Several pictures are on their way.** Requests start only when the screen is refreshed, and one picture
  is up to 40 of them. With room for a single picture each delay costs a refresh, and a video of
  3840 × 2160 with 60 pictures a second played at 53 on a screen with 60 refreshes. So a video may have
  128 requests, where everything else has 24 at most. One worker answers them all from memory. For the same
  reason the player asks for the next picture when it hears that the last one is on screen, and not a
  refresh later.
- **The colours are computed here**, from the brightness and the two colours that the decoder gives, by
  a rule in [`picture.md`](../picture.md). If the browser draws a decoded picture, the result differs
  between browsers and graphics cards. A value that somebody reads must not.
- **Of a video only the level on screen is loaded.** All levels are cut from the same decoded picture, so
  a coarse one would come no sooner. If it was asked for first, the decoder had to go through the same
  pictures twice. For the same reason a video does not get coarser to keep its pace
  ([ADR 18](0018-what-plays-keeps-its-pace.md)): it plays slower and leaves nothing out.
- **Nobody looks at the rest of the file behind the user's back.** A video opens with its full range,
  because it was made for a screen. The histogram looks at three of its pictures, and rests while it
  plays. So does the reading under the pointer: the decoder would have to go back for each value, because a
  smaller picture may be on screen.
- **If Lens cannot show it rightly, the player shows it.** That is so for more than 8 bits, HDR and codecs
  that this browser does not have. Before a video opens, its first picture has to come out of the
  decoder, because some browsers say yes to what they cannot do. A video with sound opens in the player
  at first, because Lens is silent, and has a button that opens it here.

## Consequences

Chromium on an M4 Max, WebGPU, on screens with 60 and with 120 refreshes a second. How many pictures a
second came in Safari's engine is in brackets. The last column is how long a jump to any place in the video
takes, in the middle of all that were tried, and at most:

| Recording | Line | First picture | Plays | Jump |
|---|---|---|---|---|
| 1280 × 720, 30 a second | next door | 0.27 s | 30 a second (30) | 0.03 s, 0.09 s |
| 1920 × 1080, 60 a second | next door | 0.21 s | 60 a second (57) | 0.06 s, 0.08 s |
| 3360 × 2100, 60 a second | next door | 0.23 s | 60 a second (55) | 0.07 s, 0.16 s |
| 3840 × 2160, 60 a second | next door | 0.23 s | 60 a second (55) | 0.03 s, 0.14 s |
| 1280 × 720, 30 a second | 20 Mbit/s | 0.63 s | 30 a second | 0.03 s, 1.3 s |
| 1920 × 1080, 60 a second | 20 Mbit/s | 0.57 s | 60 a second | 0.07 s, 0.5 s |

- The colours are right. Decoded pictures of two recordings were also converted by ffmpeg, which was told
  where the samples of colour lie. With the rules for HD, for older video and for the full range, no value
  differs by more than 1 of 255. Left to itself, ffmpeg puts these samples elsewhere, and 3 % of the values
  differ, at the edges of colours.
- Decoders of a Mac may change the range of the samples, and say so of each picture. Safari's engine makes
  the full range of every H.264 and HEVC. There 99 of 100 values are at most 1 of 255 away, and the
  furthest was 3.1. Chromium does the opposite with a file that has the full range, and blends colours across
  hard edges on the way: there a colour can be far off, as in the player.
- A jump on a slow line waits for all pictures since the last key. Nobody can change this but whoever
  writes the file.
- Of a video of any length no more is fetched than what is looked at, and the list of its pictures, with 16
  bytes for each.
- The module for videos has 95 kB. It is loaded with the first video.
- Which videos open depends on the browser. HEVC, for example, needs hardware for it.
- Decoders do not all give the same samples for a damaged file. Those of an undamaged one are laid down in
  the standards.
- Some microscopes write AVI files whose pictures are plain samples or a JPEG each. No browser plays
  these. The server reads them like any other file.

## Alternatives

*The `video` element* shows a picture near the asked time, not a certain one, and gives no samples
without a canvas in between. *Decoding on the server* costs a processor for everybody who watches, sends
pictures where the file is much smaller, and needs a large program written in C that reads hostile files.
*A decoder of our own in WebAssembly* would be the same everywhere, but would do without the hardware, and
make every download larger. *The decoded picture as a texture* saves the copy, but only the browser knows
how it computes the colours, and the atlas, the levels and the values would need a second way.
