# 17. All textures of a program are of one type

Accepted, 2026-12-23

## Context

The first picture on a computer waits until its program is compiled
([ADR 14](0014-programs-in-the-background.md)). On a Mac, most of that time did not go into the
program. Metal's compiler needs 0.1 s for every *type* of texture that a program knows, such as
"two dimensions, whole numbers". How many textures there are of a type, and how often they are
read, makes no difference:

| a program that reads | is translated in |
|---|---|
| no texture | 4 to 29 ms |
| one 3D texture of floats | 95 to 105 ms |
| four 3D textures of floats | 94 to 109 ms |
| a 3D and a 2D texture of floats, and a 2D texture of whole numbers | 294 to 320 ms |

The last row is what our programs read: samples and ranges, colours, and the page table. Safari
does this work twice. It also compiles one program after the other in the place where it draws,
even if it is asked to do so in the background. So the first slice came after 1.4 s, and the
first volume after another 1.7 s, in which no other picture could move.

## Decision

- Everything that a pass reads is a 3D texture of floats. A layer of a table has 256 × 256
  entries, and most tables have one.
- A page entry is stored as two floats. A float holds whole numbers below 2²⁴ exactly, so the
  two have room for the 48 bits that are used (`programs/inputs.rs`).
- One program puts pictures on the canvas, whether they are copied or enlarged.
- A test counts the types in every program.

## Consequences

Measured on an M4 Max with programs that no cache knew:

| | before | now |
|---|---|---|
| Safari 27: first slice of a new page | 1.40 s | 0.76 s |
| Safari 27: the two programs of a volume | 1.70 s | 0.87 s |
| Chrome: the program for slices | 0.25 to 0.29 s | 0.16 s |
| Chrome: the programs for a lit volume | 0.33 and 0.41 s | 0.21 and 0.28 s |

- Pictures take as long as before: 1.001 times the time, on average over 30 kinds of them.
- The page table has room for 2²⁴ entries on every GPU. The most that we have seen are 96,000,
  in a view deep into a volume of 10,240 × 10,240 × 5,120 samples with four channels.
- Programs that gather rays know one type more, because a GPU can only draw to other textures.

## Alternatives

*A buffer for the page table* does not exist in WebGL2. *Colours computed in the program*
instead of a table would save nothing now, and tables are exact.
