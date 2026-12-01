//! `recon16` through the decoder: the fixtures decode as they do by default (same shape, same
//! error, close pixels), on any number of threads, and scale and region stay unsupported.
mod common;

use common::{dec, fixtures, opts, read};
use jpeg::{DecodeOptions, Error, Format, Image, Limits, Recon16Chroma, Rect, decode, recon16};
use std::sync::atomic::AtomicBool;

fn with(chroma: Recon16Chroma, format: Format) -> DecodeOptions<'static> {
    DecodeOptions {
        recon: recon16(chroma),
        ..opts(format, 1)
    }
}

fn samples(i: &Image) -> Vec<&[u8]> {
    match i {
        Image::Gray(g) => vec![&g.pix],
        Image::Rgba(r) => vec![&r.pix],
        Image::YCbCr(y) => vec![&y.y, &y.cb, &y.cr],
    }
}

#[test]
fn fixtures_decode_close_to_the_default() {
    let mut close = 0;
    for name in fixtures() {
        let src = read(&format!("jpg/{name}"));
        for format in [Format::Rgba, Format::YCbCr, Format::Gray] {
            let base = dec(&src, &opts(format, 1));
            for chroma in [Recon16Chroma::Triangle, Recon16Chroma::Nearest] {
                let got = dec(&src, &with(chroma, format));
                let (base, got) = match (&base, got) {
                    (Ok(b), Ok(g)) => (b, g),
                    (Err(b), Err(g)) => {
                        assert_eq!(*b, g, "{name} {format:?}");
                        continue;
                    }
                    _ => panic!("{name} {format:?}: one decode failed"),
                };
                assert_eq!(base.error, got.error, "{name} {format:?}");
                assert_eq!(base.image.bounds(), got.image.bounds());
                for (b, g) in samples(&base.image).into_iter().zip(samples(&got.image)) {
                    assert_eq!(b.len(), g.len(), "{name} {format:?}");
                    if !name.starts_with("svs") || chroma != Recon16Chroma::Triangle {
                        continue;
                    }
                    let sum: u64 = b.iter().zip(g).map(|(&b, &g)| b.abs_diff(g) as u64).sum();
                    let mean = sum as f64 / b.len() as f64;
                    assert!(mean < 1.0, "{name} {format:?}: mean difference {mean}");
                    close += 1;
                }
            }
        }
    }
    assert!(close > 0);
}

#[test]
fn any_thread_count() {
    for name in [
        "synth_restart_227x149.jpg",
        "synth_420_227x149.jpg",
        "svs_420_512x512.jpg",
    ] {
        let src = read(&format!("jpg/{name}"));
        let o = with(Recon16Chroma::Triangle, Format::Rgba);
        let on = |max_threads| {
            let l = Limits {
                max_threads,
                ..Limits::default()
            };
            decode(&src, &o, &l, &AtomicBool::new(false)).unwrap()
        };
        assert_eq!(on(1), on(4), "{name}");
    }
}

#[test]
fn scale_and_region_are_unsupported() {
    let src = read("jpg/synth_420_16x16.jpg");
    let o = with(Recon16Chroma::Triangle, Format::Rgba);
    let scaled = DecodeOptions { scale: 2, ..o };
    let region = DecodeOptions {
        region: Some(Rect::new(0, 0, 8, 8)),
        ..o
    };
    for o in [scaled, region] {
        assert_eq!(dec(&src, &o).unwrap_err(), Error::Unsupported);
    }
}

/// The decoder calls the IDCT of `recon16` directly; through a hook of the caller's own it gives
/// the same pixels.
#[test]
fn direct_idct_equals_the_hook() {
    fn own(dst: &mut [u8], stride: usize, coef: &[i32; 64]) {
        let h = recon16(Recon16Chroma::Triangle).idct.unwrap();
        h(dst, stride, coef);
        std::hint::black_box(&dst);
    }
    for name in fixtures() {
        let src = read(&format!("jpg/{name}"));
        for format in [Format::Rgba, Format::YCbCr, Format::Gray] {
            let direct = with(Recon16Chroma::Triangle, format);
            let mut hooked = direct;
            hooked.recon.idct = Some(own);
            assert_eq!(dec(&src, &direct), dec(&src, &hooked), "{name} {format:?}");
        }
    }
}

/// A reused `Decoder` keeps its buffers: nothing of the frame before shows, also in the planes
/// that start uncleared and after a cut stream.
#[test]
fn reuse_equals_one_shot() {
    let l = Limits::default();
    let no = AtomicBool::new(false);
    for chroma in [Recon16Chroma::Triangle, Recon16Chroma::Nearest] {
        for format in [Format::Rgba, Format::YCbCr] {
            let o = with(chroma, format);
            let mut dec = jpeg::Decoder::new();
            for name in fixtures() {
                let src = read(&format!("jpg/{name}"));
                for s in [&src[..], &src[..src.len() * 3 / 4]] {
                    let got = dec.decode(s, &o, &l, &no).cloned();
                    assert_eq!(got, decode(s, &o, &l, &no), "{name} {format:?} {}", s.len());
                }
            }
        }
    }
}
