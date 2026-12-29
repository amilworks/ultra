# 8. Channels are mixed as sRGB code values

Accepted, 2026-12-22

## Context

Two channels at the same place can be added as light (linear) or as the numbers in
`#rrggbb` (code values). Today's slices add code values and today's volumes take the
maximum in linear light, so the same cell has two colours in two views.

## Decision

Brightness is looked up in the channel's colour table and the results are added as code
values, limited to 1. Taking the maximum is the other choice, offered by name. Both work
the same in slices and volumes.

## Consequences

- A single grey channel shows exactly the grey level that its window defines. A calibrated
  reading of the screen stays possible.
- Pictures match ImageJ, napari and the previews the server makes.
- Overlaps are darker than light would be. That is the familiar look of merged channels.
