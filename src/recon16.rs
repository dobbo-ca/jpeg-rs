//! 16-bit fixed-point reconstruction: an inverse DCT in saturating 16-bit arithmetic, triangle
//! chroma upsampling and a 14-bit YCbCr to RGB conversion, as a ready-made [`Recon`]. The inverse
//! DCT is a translation of third-party code: see NOTICE for the origin and licence, and
//! `docs/decisions.md` for the source of every constant.

use crate::decoder::Recon;
use crate::image::{Rgba, Subsample, YCbCr};
use crate::sample::{h2v1_row_with, h2v2_row_with};
use crate::scan::{Idct, IdctHook};
use crate::simd::{self, Tier};

/// How [`recon16`] upsamples the chroma of 4:2:2 and 4:2:0. 4:4:4 needs no upsampling, and every
/// other ratio is upsampled by [`Nearest`](Recon16Chroma::Nearest).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Recon16Chroma {
    /// 3/4 of the nearer sample and 1/4 of the further one, in each subsampled direction. The
    /// samples past the image rect (block padding) are neighbours like any other; the first and
    /// the last sample of the padded plane repeat.
    #[default]
    Triangle,
    /// Each sample is replicated.
    Nearest,
}

/// The 16-bit fixed-point reconstruction: [`Recon`] with its own IDCT, chroma upsampling and
/// colour conversion. It does not match libjpeg-turbo; `docs/parity.md` says what it matches. As
/// any `Recon` it is for scale 1 and no region ([`Error::Unsupported`](crate::Error::Unsupported)
/// otherwise). The hooks allocate nothing and spawn no thread, and a buffer too short for its rect
/// leaves the rows that do not fit unwritten. Called directly on a cropped [`YCbCr`], a chroma row is
/// the `c_stride` samples from its start: what lies right of the crop counts as padding.
///
/// ```
/// use jpeg::{DecodeOptions, Format, Recon16Chroma, recon16};
/// let o = DecodeOptions {
///     format: Format::Rgba,
///     recon: recon16(Recon16Chroma::Triangle),
///     ..Default::default()
/// };
/// # let _ = o;
/// ```
pub const fn recon16(chroma: Recon16Chroma) -> Recon {
    Recon {
        idct: Some(idct_hook),
        to_rgba: Some(match chroma {
            Recon16Chroma::Triangle => triangle_hook,
            Recon16Chroma::Nearest => nearest_hook,
        }),
    }
}

fn idct_hook(dst: &mut [u8], stride: usize, coef: &[i32; 64]) {
    // The source multiplies coefficient and quantizer in 16 bits and keeps the low half.
    let c: [i16; 64] = std::array::from_fn(|i| coef[i] as i16);
    idct_dq(simd::tier(), &c, &[1; 64], dst, stride);
}

/// How the decoder runs the hook `h`: this module's own is called without copying the
/// coefficients ([`idct_block`]). Any other function, and this one if its address does not compare
/// equal, is called as a hook, with the same output.
pub(crate) fn idct_of(h: IdctHook) -> Idct {
    if std::ptr::fn_addr_eq(h, idct_hook as IdctHook) {
        Idct::Recon16
    } else {
        Idct::Hook(h)
    }
}

/// [`idct_dq`] in the detected tier. `may_ac` false means `coef` has no AC coefficient.
pub(crate) fn idct_block(
    coef: &[i16; 64],
    may_ac: bool,
    quant: &[u16; 64],
    dst: &mut [u8],
    stride: usize,
) {
    if may_ac {
        idct_dq(simd::tier(), coef, quant, dst, stride);
    } else {
        let rows = idct_dc(coef[0].wrapping_mul(quant[0] as i16));
        put(dst, stride, |r| [rows[r]; 8]);
    }
}

/// The inverse DCT of the low 16 bits of `coef * quant`, in tier `t`. Rows that `dst` has no room
/// for are left out.
pub(crate) fn idct_dq(t: Tier, coef: &[i16; 64], quant: &[u16; 64], dst: &mut [u8], stride: usize) {
    if simd::idct16_try(t, coef, quant, dst, stride) {
        return;
    }
    let c: [i16; 64] = std::array::from_fn(|i| coef[i].wrapping_mul(quant[i] as i16));
    if c[1..].iter().fold(0, |a, &v| a | v) == 0 {
        let rows = idct_dc(c[0]);
        put(dst, stride, |r| [rows[r]; 8]);
    } else {
        let out = idct(&c);
        put(dst, stride, |r| out.as_chunks::<8>().0[r]);
    }
}

/// The eight rows of a block into `dst`, those that fit.
#[inline(always)]
fn put(dst: &mut [u8], stride: usize, row: impl Fn(usize) -> [u8; 8]) {
    for r in 0..8usize {
        let at = r.saturating_mul(stride);
        if let Some(d) = dst.get_mut(at..at.saturating_add(8)) {
            d.copy_from_slice(&row(r));
        }
    }
}

fn triangle_hook(dst: &mut Rgba, src: &YCbCr) {
    to_rgba(simd::tier(), dst, src, true);
}

fn nearest_hook(dst: &mut Rgba, src: &YCbCr) {
    to_rgba(simd::tier(), dst, src, false);
}

// ---- inverse DCT ----

/// Fractional bits the row pass keeps.
const ACC: u32 = 5;
const ROW_SHIFT: u32 = 16 - ACC;
const COL_SHIFT: u32 = 1 + ACC;

/// The rounding term of each row: one half, plus a correction of the column pass's truncations.
pub(crate) const ROW_ROUND: [i32; 8] = {
    let half = 1 << (ROW_SHIFT - 1);
    let k = 6 - ACC as i32;
    [
        half - 1024 * k + 65536,
        half + 1877 * k,
        half + 1236 * k,
        half + 680 * k,
        half,
        half - 569 * k,
        half - 512 * k,
        half - 651 * k,
    ]
};

/// Row weights, one table for each pair of rows that share a column weight: rows 0 and 4, 1 and 7,
/// 2 and 6, 3 and 5. The first 16 are for the even coefficients (0, 2, 4, 6), the rest for the odd.
#[rustfmt::skip]
pub(crate) const T04: [i16; 32] = [
    16384,  21407,  16384,   8867, -16384,  21407,  16384,  -8867,
    16384,  -8867,  16384, -21407,  16384,   8867, -16384, -21407,
    22725,  19266,  19266,  -4520,   4520,  19266,  19266, -22725,
    12873, -22725,   4520, -12873,  12873,   4520, -22725, -12873,
];
#[rustfmt::skip]
pub(crate) const T17: [i16; 32] = [
    22725,  29692,  22725,  12299, -22725,  29692,  22725, -12299,
    22725, -12299,  22725, -29692,  22725,  12299, -22725, -29692,
    31521,  26722,  26722,  -6270,   6270,  26722,  26722, -31521,
    17855, -31521,   6270, -17855,  17855,   6270, -31521, -17855,
];
#[rustfmt::skip]
pub(crate) const T26: [i16; 32] = [
    21407,  27969,  21407,  11585, -21407,  27969,  21407, -11585,
    21407, -11585,  21407, -27969,  21407,  11585, -21407, -27969,
    29692,  25172,  25172,  -5906,   5906,  25172,  25172, -29692,
    16819, -29692,   5906, -16819,  16819,   5906, -29692, -16819,
];
#[rustfmt::skip]
pub(crate) const T35: [i16; 32] = [
    19266,  25172,  19266,  10426, -19266,  25172,  19266, -10426,
    19266, -10426,  19266, -25172,  19266,  10426, -19266, -25172,
    26722,  22654,  22654,  -5315,   5315,  22654,  22654, -26722,
    15137, -26722,   5315, -15137,  15137,   5315, -26722, -15137,
];

pub(crate) const ROW_TABLE: [&[i16; 32]; 8] = [&T04, &T17, &T26, &T35, &T04, &T35, &T26, &T17];

/// tan(pi/16), tan(2 pi/16), tan(3 pi/16) - 1 and cos(4 pi/16) - 1 in 16 bits.
pub(crate) const TG1: i16 = 13036;
pub(crate) const TG2: i16 = 27146;
pub(crate) const TG3: i16 = -21746;
pub(crate) const COS4: i16 = -19195;

/// The 32-bit sum of two 16-bit products, exact: no weight is below -31521.
fn madd(a: i16, x: i16, b: i16, y: i16) -> i32 {
    a as i32 * x as i32 + b as i32 * y as i32
}

/// Saturates to 16 bits.
fn sat(v: i32) -> i16 {
    v.clamp(i16::MIN as i32, i16::MAX as i32) as i16
}

/// The high half of the 32-bit product.
fn mulhi(a: i16, b: i16) -> i16 {
    ((a as i32 * b as i32) >> 16) as i16
}

/// One row of the row pass. The four terms of a sum wrap in 32 bits.
fn idct_row(x: &[i16; 8], t: &[i16; 32], round: i32) -> [i16; 8] {
    // Half `o` of the table (0 even, 16 odd) times the coefficients of that parity; output `k`
    // takes its other two products from the table's second row.
    let sum = |k: usize, o: usize| {
        let p = o / 16;
        let (c0, c2, c4, c6) = (x[p], x[2 + p], x[4 + p], x[6 + p]);
        let t = &t[o..o + 16];
        if k < 2 {
            madd(c0, t[2 * k], c2, t[2 * k + 1]).wrapping_add(madd(
                c4,
                t[12 + 2 * k],
                c6,
                t[13 + 2 * k],
            ))
        } else {
            madd(c4, t[2 * k], c6, t[2 * k + 1]).wrapping_add(madd(
                c0,
                t[4 + 2 * k],
                c2,
                t[5 + 2 * k],
            ))
        }
    };
    let mut out = [0i16; 8];
    for k in 0..4 {
        let a = sum(k, 0).wrapping_add(round);
        let b = sum(k, 16);
        out[k] = sat(a.wrapping_add(b) >> ROW_SHIFT);
        out[7 - k] = sat(a.wrapping_sub(b) >> ROW_SHIFT);
    }
    out
}

/// One column of the column pass, with the level shift and the clamp to 8 bits.
fn idct_col(x: [i16; 8]) -> [u8; 8] {
    let add = i16::saturating_add;
    let sub = i16::saturating_sub;
    let t3 = add(mulhi(x[3], TG3), x[3]);
    let t5 = add(mulhi(x[5], TG3), x[5]);
    let tm765 = add(t5, x[3]);
    let tm465 = sub(x[5], t3);

    let t1 = mulhi(x[1], TG1);
    let t7 = mulhi(x[7], TG1);
    let tp765 = add(x[1], t7);
    let tp465 = sub(t1, x[7]);

    let t7 = add(tp765, tm765);
    let tp65 = sub(tp765, tm765);
    let t4 = add(tp465, tm465);
    let tm65 = sub(tp465, tm465);

    let t2 = mulhi(x[2], TG2);
    let t6 = mulhi(x[6], TG2);
    let tm03 = add(x[2], t6);
    let tm12 = sub(t2, x[6]);

    let t5 = sub(tp65, tm65);
    let t6 = add(tp65, tm65);
    let t5 = add(mulhi(t5, COS4), t5);
    let t6 = add(mulhi(t6, COS4), t6);

    let tp03 = add(x[0], x[4]);
    let tp12 = sub(x[0], x[4]);

    let t0 = add(tp03, tm03);
    let t3 = sub(tp03, tm03);
    let t1 = add(tp12, tm12);
    let t2 = sub(tp12, tm12);

    [
        add(t0, t7),
        add(t1, t6),
        add(t2, t5),
        add(t3, t4),
        sub(t3, t4),
        sub(t2, t5),
        sub(t1, t6),
        sub(t0, t7),
    ]
    .map(|y| ((y >> COL_SHIFT) + 128).clamp(0, 255) as u8)
}

/// The inverse DCT of one block of dequantized coefficients in natural order.
fn idct(c: &[i16; 64]) -> [u8; 64] {
    let mut w = [[0i16; 8]; 8];
    for (r, row) in c.as_chunks::<8>().0.iter().enumerate() {
        w[r] = idct_row(row, ROW_TABLE[r], ROW_ROUND[r]);
    }
    let mut out = [0u8; 64];
    for x in 0..8 {
        let col = idct_col(std::array::from_fn(|r| w[r][x]));
        for (r, v) in col.into_iter().enumerate() {
            out[8 * r + x] = v;
        }
    }
    out
}

/// The value of each row of [`idct`] of a block with no AC coefficient. Every column is the same,
/// but not every row: the row pass gives `8 dc + 32` in row 0, and the rounding terms of rows 1 and
/// 2 leave a 1 there, which the column pass adds to the rows as below.
fn idct_dc(dc: i16) -> [u8; 8] {
    let x0 = 8 * dc as i32 + 32;
    [2, 0, 0, -1, -1, 0, 0, 0].map(|k| (((x0 + k) >> COL_SHIFT) + 128).clamp(0, 255) as u8)
}

// ---- colour conversion ----

/// The colour formula in 14-bit fixed point: each constant times 2^14, rounded.
///
/// `R = Y + 1.40200 Cr - 179.456`
/// `G = Y - 0.34414 Cb - 0.71414 Cr + 135.45984`
/// `B = Y + 1.77200 Cb - 226.816`
const BITS: u32 = 14;
pub(crate) const CR_R: i32 = 22970;
pub(crate) const CB_G: i32 = -5638;
pub(crate) const CR_G: i32 = -11700;
pub(crate) const CB_B: i32 = 29032;
pub(crate) const OFF_R: i32 = -2940207;
pub(crate) const OFF_G: i32 = 2219374;
pub(crate) const OFF_B: i32 = -3716153;
pub(crate) const HALF: i32 = 1 << (BITS - 1);

/// One row of YCbCr to RGBA, alpha 255. The three rows have the same length, `dst` four times it.
fn color_row(dst: &mut [u8], y: &[u8], cb: &[u8], cr: &[u8]) {
    for (((d, &y), &cb), &cr) in dst.as_chunks_mut::<4>().0.iter_mut().zip(y).zip(cb).zip(cr) {
        let y = (y as i32) << BITS;
        let (cb, cr) = (cb as i32, cr as i32);
        let out = |v: i32| ((v + HALF) >> BITS).clamp(0, 255) as u8;
        *d = [
            out(y + CR_R * cr + OFF_R),
            out(y + CB_G * cb + CR_G * cr + OFF_G),
            out(y + CB_B * cb + OFF_B),
            255,
        ];
    }
}

/// [`color_row`] in tier `t`: the SIMD kernel does its blocks and, on a row of 16 or more, the
/// last 16 pixels again; the scalar loop does the rest.
pub(crate) fn color_row_with(t: Tier, dst: &mut [u8], y: &[u8], cb: &[u8], cr: &[u8]) {
    let n = y.len();
    let mut done = simd::color16_row(t, dst, y, cb, cr);
    if done > 0 && done < n && n >= 16 {
        let c = n - 16;
        simd::color16_row(t, &mut dst[4 * c..], &y[c..], &cb[c..], &cr[c..]);
        done = n;
    }
    color_row(&mut dst[4 * done..], &y[done..], &cb[done..], &cr[done..]);
}

// ---- upsampling ----

/// Pixels of one step of a row: the chroma scratch is on the stack.
const STEP: usize = 1024;

/// `len` samples of row `y` of a plane, if it holds them.
fn row(p: &[u8], stride: usize, y: usize, len: usize) -> Option<&[u8]> {
    let at = y.checked_mul(stride)?;
    p.get(at..at.checked_add(len)?)
}

/// Chroma columns `c0..c1` of a row, upsampled two to one; `near` and `far` are whole rows of the
/// padded plane, and `far` is `None` for H2V1. Returns where the first output is in `buf`.
fn triangle(
    t: Tier,
    buf: &mut [u8; STEP + 4],
    near: &[u8],
    far: Option<&[u8]>,
    c0: usize,
    c1: usize,
) -> usize {
    // One more column on each side, where the plane has it, so no step ends in the row kernels'
    // first and last column cases; their outputs are dropped.
    let len = far.map_or(near.len(), |f| near.len().min(f.len()));
    let (s0, s1) = (c0.saturating_sub(1), (c1 + 1).min(len));
    let n = s1 - s0;
    match far {
        None => h2v1_row_with(t, buf, &near[s0..s1], n, 2 * n),
        Some(far) => h2v2_row_with(t, buf, &near[s0..s1], &far[s0..s1], n, 2 * n),
    }
    2 * (c0 - s0)
}

/// Each sample of `s`, `N` times.
fn replicate<const N: usize>(buf: &mut [u8], s: &[u8]) {
    for (d, &v) in buf.as_chunks_mut::<N>().0.iter_mut().zip(s) {
        *d = [v; N];
    }
}

/// Upsamples and converts `src` into `dst`. Both rects count from their own origin.
fn to_rgba(t: Tier, dst: &mut Rgba, src: &YCbCr, smooth: bool) {
    let side = |a: i32, b: i32| usize::try_from(a.min(b)).unwrap_or(0);
    let w = side(dst.rect.width(), src.rect.width());
    let h = side(dst.rect.height(), src.rect.height());
    let (hx, vx) = match src.ratio {
        Subsample::S444 => (1, 1),
        Subsample::S422 => (2, 1),
        Subsample::S420 => (2, 2),
        Subsample::S440 => (1, 2),
        Subsample::S411 => (4, 1),
        Subsample::S410 => (4, 2),
    };
    let (cw, cs) = (w.div_ceil(hx), src.c_stride);
    let Some(out_len) = w.checked_mul(4) else {
        return;
    };
    if w == 0 || cs < cw {
        return;
    }
    // The chroma rows the planes hold, block padding included. The last one may end before its
    // stride, as in a cropped image; the samples it has are the row.
    let clen = src.cb.len().min(src.cr.len());
    let rows = clen.checked_sub(cw).map_or(0, |v| v / cs + 1);
    let plane_row = |y: usize| -> Option<std::ops::Range<usize>> {
        let at = y.checked_mul(cs)?;
        let end = at.saturating_add(cs).min(clen);
        (end.checked_sub(at)? >= cw).then_some(at..end)
    };
    let smooth = smooth && hx == 2;
    let (mut cbs, mut crs) = ([0u8; STEP + 4], [0u8; STEP + 4]);
    for y in 0..h {
        let cy = y / vx;
        // The row above for an even output row, the row below for an odd one; the plane's first
        // and last row repeat.
        let fy = match (vx == 2, y % 2 == 1) {
            (false, _) => cy,
            (true, false) => cy.saturating_sub(1),
            (true, true) => (cy + 1).min(rows.saturating_sub(1)),
        };
        let (Some(yr), Some(near), Some(far)) = (
            row(&src.y, src.y_stride, y, w),
            plane_row(cy),
            plane_row(fy),
        ) else {
            return;
        };
        let (cb, cr) = (&src.cb[near.clone()], &src.cr[near]);
        let (fcb, fcr) = (&src.cb[far.clone()], &src.cr[far]);
        let out = y
            .checked_mul(dst.stride)
            .and_then(|at| dst.pix.get_mut(at..at.checked_add(out_len)?));
        let Some(out) = out else {
            return;
        };
        if hx == 1 {
            color_row_with(t, out, yr, &cb[..w], &cr[..w]);
            continue;
        }
        let far = |f| (vx == 2).then_some(f);
        for (k, (out, yr)) in out.chunks_mut(4 * STEP).zip(yr.chunks(STEP)).enumerate() {
            let c0 = k * (STEP / hx);
            let c1 = c0 + yr.len().div_ceil(hx);
            let mut at = 0;
            if smooth {
                at = triangle(t, &mut cbs, cb, far(fcb), c0, c1);
                triangle(t, &mut crs, cr, far(fcr), c0, c1);
            } else {
                for (d, s) in [(&mut cbs, cb), (&mut crs, cr)] {
                    match hx {
                        2 => replicate::<2>(d, &s[c0..c1]),
                        _ => replicate::<4>(d, &s[c0..c1]),
                    }
                }
            }
            color_row_with(t, out, yr, &cbs[at..at + yr.len()], &crs[at..at + yr.len()]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Rect;
    use crate::sample::{YccGeom, YccPlanes, ycbcr_upsample_convert};
    use std::sync::atomic::AtomicBool;

    // The vectors: tests/data/recon16/README.md has the format and the seeds.
    const TXT: &str = include_str!("../tests/data/recon16/vectors.txt");
    const BIN: &[u8] = include_bytes!("../tests/data/recon16/vectors.bin");
    const IDCT_BIN: usize = 8 * 32 * 64;
    const FNV0: u64 = 0xcbf2_9ce4_8422_2325;

    fn fnv(h: u64, b: &[u8]) -> u64 {
        b.iter()
            .fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
    }

    struct Rng(u64);

    impl Rng {
        fn class(k: u64) -> Rng {
            Rng(0x5eed_0000_0000_0000 + k)
        }
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 32) as u32
        }
        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }
    }

    /// The count, input digest and output digest of one line of `vectors.txt`.
    fn line(k: u64) -> (u32, u64, u64) {
        let f: Vec<&str> = TXT
            .lines()
            .map(|l| l.split(' ').collect::<Vec<_>>())
            .find(|f| f[1] == k.to_string())
            .unwrap();
        let hex = |s| u64::from_str_radix(s, 16).unwrap();
        (f[3].parse().unwrap(), hex(f[4]), hex(f[5]))
    }

    /// Block `i` of IDCT class `k`.
    fn block(k: u64, i: u32, r: &mut Rng) -> ([i16; 64], [u16; 64]) {
        let mut c = [0i16; 64];
        let mut q = [1u16; 64];
        let mut quant = |r: &mut Rng, n| q.iter_mut().for_each(|q| *q = 1 + r.below(n) as u16);
        match k {
            1 => c[0] = i as i16,
            2 => c[(i % 64) as usize] = r.next() as i16,
            3 => c.iter_mut().for_each(|c| {
                *c = match r.next() & 3 {
                    0 => 0,
                    1 => i16::MAX,
                    2 => i16::MIN,
                    _ => r.next() as i16,
                }
            }),
            4 => {
                for _ in 0..1 + r.below(8) {
                    let p = r.below(64) as usize;
                    c[p] = (r.below(2048) as i32 - 1024) as i16;
                }
                quant(r, 64);
            }
            5 => {
                c.iter_mut()
                    .for_each(|c| *c = (r.below(512) as i32 - 256) as i16);
                quant(r, 16);
            }
            6 => {
                c.iter_mut().for_each(|c| *c = r.next() as i16);
                q.iter_mut().for_each(|q| *q = r.next() as u16);
            }
            7 => {
                let mask = r.next();
                for (j, c) in c.iter_mut().enumerate() {
                    if mask >> (j / 8) & 1 == 1 {
                        *c = (r.below(128) as i32 - 64) as i16;
                    }
                }
                quant(r, 32);
            }
            _ => {
                for j in 0..64 {
                    let f = (j / 8 + j % 8) as u32;
                    let m = (1024 >> (f / 2)) + 1;
                    c[j] = (r.below(2 * m) as i32 - m as i32) as i16;
                    q[j] = 1 + f as u16;
                }
            }
        }
        (c, q)
    }

    /// The coefficients as the decoder hands them to an [`IdctHook`](crate::IdctHook).
    fn dequant(c: &[i16; 64], q: &[u16; 64]) -> [i32; 64] {
        std::array::from_fn(|j| crate::dct::dequantize(c[j], q[j]) as i32)
    }

    fn hook(c: &[i32; 64]) -> [u8; 64] {
        let mut out = [0u8; 64];
        idct_hook(&mut out, 8, c);
        out
    }

    #[test]
    fn idct_vectors() {
        let mut outside = 0;
        for k in 1..=8 {
            let (count, want_in, want_out) = line(k);
            let mut r = Rng::class(k);
            let mut each = [FNV0; 2];
            let (mut hi, mut ho, mut full) = (FNV0, FNV0, FNV0);
            for i in 0..count {
                let (c, q) = block(k, i, &mut r);
                hi = c.iter().fold(hi, |h, v| fnv(h, &v.to_le_bytes()));
                hi = q.iter().fold(hi, |h, v| fnv(h, &v.to_le_bytes()));
                let d = dequant(&c, &q);
                outside += d.iter().filter(|&&v| v != v as i16 as i32).count();
                let o = hook(&d);
                if i < 32 {
                    let at = ((k - 1) as usize * 32 + i as usize) * 64;
                    assert_eq!(o, BIN[at..at + 64], "class {k} block {i}");
                }
                ho = fnv(ho, &o);
                full = fnv(full, &idct(&d.map(|v| v as i16)));
                for (h, t) in each.iter_mut().zip(tiers()) {
                    let mut o = [0u8; 64];
                    idct_dq(t, &c, &q, &mut o, 8);
                    *h = fnv(*h, &o);
                }
            }
            assert_eq!(hi, want_in, "class {k}: the inputs are not the vectors'");
            assert_eq!(ho, want_out, "class {k}");
            assert_eq!(full, want_out, "class {k}, no shortcut");
            assert_eq!(each, [want_out; 2], "class {k}, by tier");
        }
        assert!(outside > 1_000_000, "{outside} values outside i16");
    }

    #[test]
    fn dc_shortcut_equals_the_full_path() {
        for dc in i16::MIN..=i16::MAX {
            let mut c = [0i16; 64];
            c[0] = dc;
            let rows = idct_dc(dc);
            let block: [u8; 64] = std::array::from_fn(|i| rows[i / 8]);
            assert_eq!(block, idct(&c), "{dc}");
        }
    }

    /// The hook sees only the low 16 bits of a coefficient, also in the DC-only test.
    #[test]
    fn hook_truncates_to_16_bits() {
        let mut r = Rng::class(100);
        for i in 0..4096 {
            let sparse = i % 2 == 0;
            let c: [i32; 64] = std::array::from_fn(|j| {
                let v = r.next() as i32;
                if sparse && j > 0 { v << 16 } else { v }
            });
            assert_eq!(hook(&c), idct(&c.map(|v| v as i16)));
        }
        for c in [i32::MIN, i32::MAX] {
            assert_eq!(hook(&[c; 64]), idct(&[c as i16; 64]));
        }
    }

    #[test]
    fn idct_hook_short_buffers() {
        for len in 0..80 {
            for stride in [0, 1, 7, 8, 9, 31, usize::MAX / 2, usize::MAX] {
                let mut d = vec![1u8; len];
                idct_hook(&mut d, stride, &[0; 64]);
                if let Some(d) = d.get(..8) {
                    assert_eq!(d, [128; 8]);
                }
            }
        }
    }

    fn tiers() -> [Tier; 2] {
        [Tier::Scalar, simd::hardware_tier()]
    }

    fn vector_row(r: &mut Rng, row: usize, n: usize) -> Vec<u8> {
        (0..n)
            .map(|_| match row % 4 {
                1 => {
                    if r.next() & 1 == 1 {
                        255
                    } else {
                        0
                    }
                }
                2 => 100 + r.below(8) as u8,
                _ => r.next() as u8,
            })
            .collect()
    }

    #[test]
    fn upsample_vectors() {
        for t in tiers() {
            let mut bin = &BIN[IDCT_BIN..];
            for k in [9, 10] {
                let (count, want_in, want_out) = line(k);
                let mut r = Rng::class(k);
                let (mut hi, mut ho, mut rows) = (FNV0, FNV0, 0);
                for n in (2..=96).chain([127, 128, 129, 255, 256, 257]) {
                    for j in 0..16 {
                        let a = vector_row(&mut r, j, n);
                        hi = fnv(hi, &a);
                        let mut o = vec![0u8; 2 * n];
                        if k == 9 {
                            h2v1_row_with(t, &mut o, &a, n, 2 * n);
                        } else {
                            let b = vector_row(&mut r, j, n);
                            hi = fnv(hi, &b);
                            h2v2_row_with(t, &mut o, &a, &b, n, 2 * n);
                        }
                        ho = fnv(ho, &o);
                        rows += 1;
                        if j == 0 && n <= 64 {
                            let (want, rest) = bin.split_at(2 * n);
                            assert_eq!(o, want, "class {k} n {n} {t:?}");
                            bin = rest;
                        }
                    }
                }
                assert_eq!(rows, count);
                assert_eq!(hi, want_in, "class {k}: the inputs are not the vectors'");
                assert_eq!(ho, want_out, "class {k} {t:?}");
            }
            assert!(bin.is_empty());
        }
    }

    /// The formula in exact arithmetic (units of 10^-5), rounded half up, for Y = 0.
    fn exact(cb: i64, cr: i64) -> [i64; 3] {
        [
            140_200 * cr - 17_945_600,
            -34_414 * cb - 71_414 * cr + 13_545_984,
            177_200 * cb - 22_681_600,
        ]
        .map(|v| (v + 50_000).div_euclid(100_000))
    }

    /// Every chroma pair against the exact formula: Y only adds a whole number to both, and the
    /// clamp cannot make a difference of 1 larger.
    #[test]
    fn color_against_the_exact_formula() {
        let mut differ = [0u32; 3];
        for cb in 0..256 {
            for cr in 0..256 {
                let (b, r) = (cb as i32, cr as i32);
                let fixed = [
                    CR_R * r + OFF_R,
                    CB_G * b + CR_G * r + OFF_G,
                    CB_B * b + OFF_B,
                ]
                .map(|v| ((v + HALF) >> BITS) as i64);
                for (c, (f, e)) in fixed.into_iter().zip(exact(cb, cr)).enumerate() {
                    assert!((f - e).abs() <= 1, "channel {c} cb {cb} cr {cr}");
                    differ[c] += (f != e) as u32;
                }
                // The row gives the same numbers, clamped.
                let y = [0, 1, 100, 128, 254, 255, (cb ^ cr) as u8];
                let mut out = [0u8; 28];
                color_row(&mut out, &y, &[cb as u8; 7], &[cr as u8; 7]);
                for (y, o) in y.iter().zip(out.as_chunks::<4>().0) {
                    let want = fixed.map(|v| (v + *y as i64).clamp(0, 255) as u8);
                    assert_eq!(o, &[want[0], want[1], want[2], 255]);
                }
            }
        }
        // Of 65536 pairs (docs/parity.md): R depends on Cr alone and B on Cb alone.
        assert_eq!(differ, [256, 446, 512]);
    }

    fn fill(r: &mut Rng, n: usize) -> Vec<u8> {
        (0..n).map(|_| r.next() as u8).collect()
    }

    const RATIOS: [(Subsample, usize, usize); 6] = [
        (Subsample::S444, 1, 1),
        (Subsample::S422, 2, 1),
        (Subsample::S420, 2, 2),
        (Subsample::S440, 1, 2),
        (Subsample::S411, 4, 1),
        (Subsample::S410, 4, 2),
    ];

    /// Planes as the decoder makes them: padded to whole MCUs, with real samples past the rect.
    fn image(r: &mut Rng, w: usize, h: usize, (ratio, hx, vx): (Subsample, usize, usize)) -> YCbCr {
        let (mw, mh) = (w.div_ceil(8 * hx), h.div_ceil(8 * vx));
        YCbCr {
            y: fill(r, mw * hx * 8 * mh * vx * 8),
            cb: fill(r, mw * 8 * mh * 8),
            cr: fill(r, mw * 8 * mh * 8),
            y_stride: mw * hx * 8,
            c_stride: mw * 8,
            ratio,
            rect: Rect::new(0, 0, w as i32, h as i32),
        }
    }

    fn black(w: usize, h: usize, stride: usize) -> Rgba {
        Rgba {
            pix: vec![0; stride * h],
            stride,
            rect: Rect::new(0, 0, w as i32, h as i32),
        }
    }

    /// The chroma sample of pixel (x, y) by the definition, from a plane of `cw` x `ch` samples.
    fn chroma_at(
        p: &[u8],
        stride: usize,
        (cw, ch): (usize, usize),
        (hx, vx): (usize, usize),
        smooth: bool,
        (x, y): (usize, usize),
    ) -> u8 {
        let (cx, cy) = (x / hx, y / vx);
        if !smooth || hx != 2 {
            return p[cy * stride + cx];
        }
        let side = |c: usize, odd: bool, n: usize| {
            if odd {
                (c + 1).min(n - 1)
            } else {
                c.saturating_sub(1)
            }
        };
        let fx = side(cx, x % 2 == 1, cw);
        let at = |x: usize, y: usize| p[y * stride + x] as u32;
        if vx == 1 {
            let bias = 1 + x as u32 % 2;
            return ((3 * at(cx, cy) + at(fx, cy) + bias) >> 2) as u8;
        }
        let fy = side(cy, y % 2 == 1, ch);
        let col = |x| 3 * at(x, cy) + at(x, fy);
        ((3 * col(cx) + col(fx) + 8 - x as u32 % 2) >> 4) as u8
    }

    fn check(t: Tier, r: &mut Rng, w: usize, h: usize, ratio: (Subsample, usize, usize)) {
        let img = image(r, w, h, ratio);
        let f = (ratio.1, ratio.2);
        let padded = (img.c_stride, img.cb.len() / img.c_stride);
        for smooth in [false, true] {
            let mut got = black(w, h, 4 * w + 5);
            to_rgba(t, &mut got, &img, smooth);
            let mut want = black(w, h, 4 * w + 5);
            for y in 0..h {
                for x in 0..w {
                    let c = |p: &[u8]| chroma_at(p, img.c_stride, padded, f, smooth, (x, y));
                    let o = y * want.stride + 4 * x;
                    color_row(
                        &mut want.pix[o..o + 4],
                        &[img.y[y * img.y_stride + x]],
                        &[c(&img.cb)],
                        &[c(&img.cr)],
                    );
                }
            }
            assert!(got == want, "{w}x{h} {:?} smooth {smooth} {t:?}", ratio.0);
        }
    }

    #[test]
    fn to_rgba_is_the_definition() {
        let mut r = Rng::class(101);
        for t in tiers() {
            for ratio in RATIOS {
                for w in 1..=35 {
                    for h in [1, 2, 3, 15, 16, 17, 33] {
                        check(t, &mut r, w, h, ratio);
                    }
                }
                // Around the steps of a row.
                for w in [1023, 1024, 1025, 1026, 1027, 2047, 2048, 2049, 2051, 3000] {
                    check(t, &mut r, w, 3, ratio);
                }
            }
        }
    }

    /// Where the triangle differs from the default decode's: nowhere but the last column of an
    /// even width and the last row of an even height (the default repeats the last real sample,
    /// this one reads the block padding), and chroma planes at most 2 samples wide (the default
    /// replicates there). The weights and the rounding are the same.
    #[test]
    fn triangle_against_the_default() {
        let mut r = Rng::class(102);
        let (mut column, mut bottom, mut narrow) = (0, 0, 0);
        for (ratio, hx, vx) in [RATIOS[1], RATIOS[2]] {
            for w in 1..=40 {
                for h in 1..=20 {
                    let img = image(&mut r, w, h, (ratio, hx, vx));
                    let real = (w.div_ceil(hx), h.div_ceil(vx));
                    let padded = (img.c_stride, img.cb.len() / img.c_stride);
                    let fancy = real.0 > 2;
                    let mut def = vec![0u8; 4 * w * h];
                    ycbcr_upsample_convert(
                        &mut def,
                        4 * w,
                        &YccPlanes {
                            y: &img.y,
                            y_stride: img.y_stride,
                            cb: &img.cb,
                            cr: &img.cr,
                            c_stride: img.c_stride,
                        },
                        &YccGeom {
                            w,
                            h,
                            dsw: real.0,
                            dsh: real.1,
                            h_exp: hx,
                            v_exp: vx,
                            allow_fancy: true,
                        },
                        &mut vec![0; w],
                        &mut vec![0; w],
                        &AtomicBool::new(false),
                    )
                    .unwrap();
                    for y in 0..h {
                        for x in 0..w {
                            let c = |p: &[u8], dim, s| {
                                chroma_at(p, img.c_stride, dim, (hx, vx), s, (x, y))
                            };
                            // The model of the default is right: its colours say so.
                            let (cb, cr) = (c(&img.cb, real, fancy), c(&img.cr, real, fancy));
                            let mut px = [0u8; 4];
                            let yv = img.y[y * img.y_stride + x];
                            crate::sample::color_row_with(
                                Tier::Scalar,
                                &mut px,
                                &[yv],
                                &[cb],
                                &[cr],
                            );
                            assert_eq!(def[4 * (y * w + x)..][..4], px, "{w}x{h} ({x}, {y})");
                            if cb == c(&img.cb, padded, true) {
                                continue;
                            }
                            if !fancy {
                                narrow += 1;
                            } else if x == w - 1 && w % 2 == 0 {
                                column += 1;
                            } else if vx == 2 && y == h - 1 && h % 2 == 0 {
                                bottom += 1;
                            } else {
                                panic!("{ratio:?} {w}x{h} differs at ({x}, {y})");
                            }
                        }
                    }
                }
            }
        }
        assert!(column > 0 && bottom > 0 && narrow > 0);
    }

    /// Chroma planes that end with their last real sample, as a cropped image's: every pixel is
    /// written, and only what reads the missing padding can differ.
    #[test]
    fn planes_without_the_last_padding() {
        let mut r = Rng::class(104);
        for ratio in RATIOS {
            for (w, h) in [(1, 1), (2, 2), (9, 5), (17, 15), (30, 30), (31, 33)] {
                let full = image(&mut r, w, h, ratio);
                let mut cut = full.clone();
                let (cw, ch) = (w.div_ceil(ratio.1), h.div_ceil(ratio.2));
                let len = (ch - 1) * cut.c_stride + cw;
                cut.cb.truncate(len);
                cut.cr.truncate(len);
                for smooth in [false, true] {
                    let (mut a, mut b) = (black(w, h, 4 * w), black(w, h, 4 * w));
                    to_rgba(simd::tier(), &mut a, &full, smooth);
                    to_rgba(simd::tier(), &mut b, &cut, smooth);
                    assert!(b.pix.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
                    for (y, (a, b)) in a.pix.chunks(4 * w).zip(b.pix.chunks(4 * w)).enumerate() {
                        let last = y + 2 * ratio.2 >= h;
                        assert!(last && smooth || a == b, "{:?} {w}x{h} row {y}", ratio.0);
                    }
                }
            }
        }
    }

    /// Any rect, stride and buffer length: no panic.
    #[test]
    fn hostile_images() {
        let mut r = Rng::class(103);
        let small = [0, 1, 2, 7, 8, 15, 16, 17, 64];
        let len = |r: &mut Rng| r.below(600) as usize;
        let stride = |r: &mut Rng| match r.below(12) {
            0 => usize::MAX,
            1 => usize::MAX / 2,
            k => small[k as usize % small.len()],
        };
        let coord = |r: &mut Rng| match r.below(8) {
            0 => i32::MIN,
            1 => i32::MAX,
            k => k as i32 * 5 - 12,
        };
        for _ in 0..20_000 {
            let rect = |r: &mut Rng| Rect::new(coord(r), coord(r), coord(r), coord(r));
            let (ly, lb, lr, ld) = (len(&mut r), len(&mut r), len(&mut r), len(&mut r));
            let img = YCbCr {
                y: vec![9; ly],
                cb: vec![8; lb],
                cr: vec![7; lr],
                y_stride: stride(&mut r),
                c_stride: stride(&mut r),
                ratio: RATIOS[r.below(6) as usize].0,
                rect: rect(&mut r),
            };
            let mut dst = Rgba {
                pix: vec![0; ld],
                stride: stride(&mut r),
                rect: rect(&mut r),
            };
            triangle_hook(&mut dst, &img);
            nearest_hook(&mut dst, &img);
        }
    }
}
