#![no_main]
use jpeg::{DecodeOptions, Format, Image, Recon16Chroma, Rect, Rgba, Subsample, YCbCr, recon16};
use libfuzzer_sys::fuzz_target;

#[path = "../common.rs"]
mod common;
use common::*;

/// The hooks called directly, with any rect, stride and buffer length: no panic.
fn hooks(src: &[u8]) {
    let b = |i: usize| src.get(i).copied().unwrap_or(0);
    let stride = |i: usize| match b(i) {
        255 => usize::MAX,
        254 => usize::MAX / 2,
        v => usize::from(v),
    };
    let coord = |i: usize| match b(i) {
        255 => i32::MAX,
        254 => i32::MIN,
        v => i32::from(v) - 16,
    };
    let rect = |i: usize| Rect::new(coord(i), coord(i + 1), coord(i + 2), coord(i + 3));
    let plane = |i: usize, unit: usize| vec![b(i + 1); usize::from(b(i)) * unit];
    let img = YCbCr {
        y: plane(0, 64),
        cb: plane(2, 16),
        cr: plane(4, 16),
        y_stride: stride(6),
        c_stride: stride(7),
        ratio: [
            Subsample::S444,
            Subsample::S422,
            Subsample::S420,
            Subsample::S440,
            Subsample::S411,
            Subsample::S410,
        ][usize::from(b(8) % 6)],
        rect: rect(9),
    };
    let mut dst = Rgba {
        pix: plane(13, 64),
        stride: 4 * stride(15).min(1 << 20),
        rect: rect(16),
    };
    for c in [Recon16Chroma::Triangle, Recon16Chroma::Nearest] {
        let r = recon16(c);
        if let Some(h) = r.to_rgba {
            h(&mut dst, &img);
        }
        if let Some(h) = r.idct {
            let coef = std::array::from_fn(|i| {
                i32::from_le_bytes([b(4 * i), b(4 * i + 1), b(4 * i + 2), b(4 * i + 3)])
            });
            h(&mut dst.pix, stride(15), &coef);
        }
    }
}

// The four option bytes and stream of the `decode` target, with the recon16 hooks: nothing panics,
// and the decode fails, or ends in the same error with the same bounds, as the default decode does.
fuzz_target!(|src: &[u8]| {
    hooks(src);
    let Some(inp) = parse(src) else {
        return;
    };
    let base = DecodeOptions {
        format: inp.format(),
        tables: inp.tables,
        ..Default::default()
    };
    let want = jpeg::decode(inp.data, &base, &limits(), &NO);
    for chroma in [Recon16Chroma::Triangle, Recon16Chroma::Nearest] {
        let o = DecodeOptions {
            recon: recon16(chroma),
            ..base
        };
        let got = jpeg::decode(inp.data, &o, &limits(), &NO);
        match (&want, &got) {
            (Ok(w), Ok(g)) => {
                assert_eq!(w.error, g.error);
                assert_eq!(w.image.bounds(), g.image.bounds());
                if let (Format::Rgba, Image::Rgba(m)) = (o.format, &g.image) {
                    // Every row was written: alpha is opaque.
                    assert!(m.pix.iter().skip(3).step_by(4).all(|&a| a == 255));
                }
            }
            (Err(w), Err(g)) => assert_eq!(w, g),
            _ => panic!("{want:?} {got:?}"),
        }
    }
});
