# Decisions: the 16-bit fixed-point reconstruction

`recon16` (`src/recon16.rs`) is a ready-made `Recon` beside the libjpeg-turbo default, which it does
not change. Its sources are third-party files under the MIT License, all with the same copyright line
and permission notice, which NOTICE carries: (1) an 8x8 inverse DCT with dequantization and level
shift, (2) triangle upsampling rows, in C and in assembly, and (3) the comments of a header.
Besides those: ITU-T T.81 and this repository.

| What | Values | From |
|---|---|---|
| Accumulator bits and the row and column shifts | 5; 11, 6 | (1), its shift macros |
| Row rounding terms | 1024 plus -1024 + 65536, 1877, 1236, 680, 0, -569, -512, -651 (each correction times 6 - 5) | (1), its correction macros |
| Row weights `T04`, `T17`, `T26`, `T35` | 32 each | (1), its row tables |
| Column constants `TG1`, `TG2`, `TG3`, `COS4` | 13036, 27146, -21746, -19195 | (1), its column constants |
| Level shift | 128, then the clamp to 8 bits | (1) |
| H2V1 triangle | weights 3 and 1, biases 1 and 2, shift 2 | (2) |
| H2V2 triangle | weights 9, 3, 3, 1, biases 8 and 7, shift 4 | (2) |
| Colour formula | 1.40200, 0.34414, 0.71414, 1.77200, -179.456, 135.45984, -226.816 | (3) |
| Colour fixed point `CR_R`, `CB_G`, `CR_G`, `CB_B` | the formula's coefficients times 2^14, rounded: 22970, -5638, -11700, 29032 | computed here |
| Colour offsets `OFF_R`, `OFF_G`, `OFF_B` | the formula's offsets times 2^14, rounded: -2940207, 2219374, -3716153 | computed here |

Choices:

- **Dequantization.** The source multiplies `i16` by `u16` and keeps the low 16 bits. `IdctHook` gets
  the full `i32` product, so the hook takes its low 16 bits: the same number.
- **DC-only blocks** take a shortcut; a test compares it with the full path for all 65536 values. It
  is not a constant block: the rounding terms of rows 1 and 2 leave a 1 in the row pass, and rows 3
  and 4 of the output can be one level lower.
- **14 bits** is the most for which every colour coefficient (and 2^14 for Y) fits an `i16`. There is no
  code to compare the colour with, only the formula: no constant was tuned, and one rule holds for
  every column. [parity.md](parity.md) has the count of differences from the exact formula.
- **Edges of the triangle.** The source's row functions take the row width from their caller. Here the
  row is the decoder's padded one, so the samples past the image are neighbours like any other, and a
  width of 1 is defined (a row of one sample, which only a caller's own `YCbCr` can have, replicates).
  Above the first row of a plane and below its last one, that row repeats, as the first and the last
  column do in the row functions.
- **4:2:0 and 4:2:2** are triangle by default, nearest as an option. 4:4:4 needs none; 4:4:0, 4:1:1 and
  4:1:0 are nearest.
- The row functions equal `sample::h2v1_row` and `sample::h2v2_row` (two or more samples), so `recon16`
  calls those, SIMD kernels included; the vectors check it.
