# recon16 vectors

Expected outputs of the 16-bit fixed-point reconstruction (`src/recon16.rs`), made by the C code it
is translated from (see NOTICE). `src/recon16.rs` generates the same inputs from the seeds and
compares.

`vectors.txt` has one line per class: kind, class number, name, count, FNV-1a 64 of the inputs,
FNV-1a 64 of the outputs. The generator is xorshift64 (13, 7, 17), seeded with
`0x5eed000000000000 + class`; a draw (`rnd`) is the high 32 bits of the new state.

IDCT classes, 65536 blocks each; the 64 coefficients (`i16`, little endian in the digest) are drawn
before the 64 quantizers (`u16`), and the C code multiplies the two:

| Class | Coefficients | Quantizers |
|---|---|---|
| 1 dc | DC = block number as `i16` | 1 |
| 2 single | position `block % 64`: `rnd` as `i16` | 1 |
| 3 sat | by `rnd & 3`: 0, 32767, -32768, `rnd` as `i16` | 1 |
| 4 sparse | `1 + rnd % 8` times: position `rnd % 64`, value `rnd % 2048 - 1024` | `1 + rnd % 64` |
| 5 dense | `rnd % 512 - 256` | `1 + rnd % 16` |
| 6 wrap | `rnd` as `i16` | `rnd` as `u16` |
| 7 rows | `mask = rnd`; row `r` is `rnd % 128 - 64` when bit `r` is set, else 0 without a draw | `1 + rnd % 32` |
| 8 decay | `m = (1024 >> (u + v) / 2) + 1`; `rnd % (2 m) - m` | `1 + u + v` |

Row classes 9 (H2V1 triangle) and 10 (H2V2 triangle, the nearer row drawn before the other): `n` = 2
to 96, 127, 128, 129, 255, 256, 257 samples, 16 rows each; a sample by `row % 4`: 0 and 3 `rnd` as
`u8`, 1 `255` when `rnd & 1` else `0`, 2 `100 + rnd % 8`.

`vectors.bin` has raw outputs: the first 32 blocks of each IDCT class (64 bytes each), then row 0 of
every `n <= 64` of class 9 and of class 10 (`2 n` bytes each).
