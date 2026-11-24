//! Image decoding with macOS ImageIO / CoreGraphics (plain C APIs, no extra crates): any format the system reads
//! (PNG, JPEG, HEIC, WebP, GIF, TIFF, BMP, ...), EXIF orientation applied, transparency composited on white,
//! optionally scaled to a given size, returned as RGB8.

use std::ffi::c_void;

type CFTypeRef = *const c_void;
#[repr(C)] #[derive(Clone, Copy)] struct CGPoint { x: f64, y: f64 }
#[repr(C)] #[derive(Clone, Copy)] struct CGSize { w: f64, h: f64 }
#[repr(C)] #[derive(Clone, Copy)] struct CGRect { o: CGPoint, s: CGSize }

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFDataCreate(alloc: CFTypeRef, bytes: *const u8, len: isize) -> CFTypeRef;
    fn CFRelease(cf: CFTypeRef);
    fn CFDictionaryCreate(alloc: CFTypeRef, keys: *const CFTypeRef, values: *const CFTypeRef, n: isize, kcb: *const c_void, vcb: *const c_void) -> CFTypeRef;
    fn CFNumberCreate(alloc: CFTypeRef, ty: isize, value: *const c_void) -> CFTypeRef;
    static kCFBooleanTrue: CFTypeRef;
    static kCFTypeDictionaryKeyCallBacks: c_void;
    static kCFTypeDictionaryValueCallBacks: c_void;
}
#[link(name = "ImageIO", kind = "framework")]
extern "C" {
    fn CGImageSourceCreateWithData(data: CFTypeRef, opts: CFTypeRef) -> CFTypeRef;
    fn CGImageSourceGetCount(src: CFTypeRef) -> usize;
    fn CGImageSourceCreateThumbnailAtIndex(src: CFTypeRef, i: usize, opts: CFTypeRef) -> CFTypeRef;
    fn CGImageSourceCopyPropertiesAtIndex(src: CFTypeRef, i: usize, opts: CFTypeRef) -> CFTypeRef;
    static kCGImageSourceCreateThumbnailFromImageAlways: CFTypeRef;
    static kCGImageSourceCreateThumbnailWithTransform: CFTypeRef;
    static kCGImageSourceThumbnailMaxPixelSize: CFTypeRef;
    static kCGImagePropertyPixelWidth: CFTypeRef;
    static kCGImagePropertyPixelHeight: CFTypeRef;
}
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGImageGetWidth(img: CFTypeRef) -> usize;
    fn CGImageGetHeight(img: CFTypeRef) -> usize;
    fn CGColorSpaceCreateWithName(name: CFTypeRef) -> CFTypeRef;
    fn CGImageGetColorSpace(img: CFTypeRef) -> CFTypeRef;
    fn CGColorSpaceGetModel(cs: CFTypeRef) -> i32;
    fn CFRetain(cf: CFTypeRef) -> CFTypeRef;
    static kCGColorSpaceSRGB: CFTypeRef;
    fn CGBitmapContextCreate(data: *mut c_void, w: usize, h: usize, bpc: usize, bpr: usize, cs: CFTypeRef, info: u32) -> CFTypeRef;
    fn CGContextSetRGBFillColor(ctx: CFTypeRef, r: f64, g: f64, b: f64, a: f64);
    fn CGContextFillRect(ctx: CFTypeRef, r: CGRect);
    fn CGContextSetInterpolationQuality(ctx: CFTypeRef, q: i32);
    fn CGContextDrawImage(ctx: CFTypeRef, r: CGRect, img: CFTypeRef);
}
extern "C" {
    fn CFDictionaryGetValue(d: CFTypeRef, key: CFTypeRef) -> CFTypeRef;
    fn CFNumberGetValue(n: CFTypeRef, ty: isize, out: *mut c_void) -> bool;
}
const K_CFNUMBER_SINT64: isize = 4;
const K_CGIMAGE_ALPHA_NONE_SKIP_LAST: u32 = 5;
const K_CGINTERPOLATION_HIGH: i32 = 3;

/// releases a CF object when dropped
struct Cf(CFTypeRef);
impl Drop for Cf { fn drop(&mut self) { if !self.0.is_null() { unsafe { CFRelease(self.0) } } } }

/// An RGB8 image, rows top to bottom.
pub struct Rgb { pub w: usize, pub h: usize, pub px: Vec<u8> }

/// Pixel size of an encoded image as stored (before EXIF orientation), without decoding it.
pub fn probe(bytes: &[u8]) -> Result<(usize, usize), String> {
    unsafe {
        let data = Cf(CFDataCreate(std::ptr::null(), bytes.as_ptr(), bytes.len() as isize));
        let src = Cf(CGImageSourceCreateWithData(data.0, std::ptr::null()));
        if src.0.is_null() || CGImageSourceGetCount(src.0) == 0 { return Err("not an image the system can decode".into()); }
        let props = Cf(CGImageSourceCopyPropertiesAtIndex(src.0, 0, std::ptr::null()));
        if props.0.is_null() { return Err("no image properties".into()); }
        let num = |k: CFTypeRef| { let n = CFDictionaryGetValue(props.0, k); let mut v = 0i64; if !n.is_null() { CFNumberGetValue(n, K_CFNUMBER_SINT64, &mut v as *mut i64 as *mut c_void); } v as usize };
        Ok((num(kCGImagePropertyPixelWidth), num(kCGImagePropertyPixelHeight)))
    }
}

/// Decode an image file's bytes (first frame), EXIF orientation applied, alpha composited on white. `size`:
/// called with the decoded (oriented) width and height, returns the size to scale to (None: keep it).
pub fn decode(bytes: &[u8], size: impl Fn(usize, usize) -> Option<(usize, usize)>) -> Result<Rgb, String> {
    let (w0, h0) = probe(bytes)?;
    if w0 == 0 || h0 == 0 { return Err("image has no pixels".into()); }
    if w0.saturating_mul(h0) > 200_000_000 { return Err(format!("image too large ({w0}x{h0})")); }
    unsafe {
        let data = Cf(CFDataCreate(std::ptr::null(), bytes.as_ptr(), bytes.len() as isize));
        let src = Cf(CGImageSourceCreateWithData(data.0, std::ptr::null()));
        // a "thumbnail" as large as the image itself is the oriented full-size image
        let maxpx = w0.max(h0) as i64;
        let num = Cf(CFNumberCreate(std::ptr::null(), K_CFNUMBER_SINT64, &maxpx as *const i64 as *const c_void));
        let keys = [kCGImageSourceCreateThumbnailFromImageAlways, kCGImageSourceCreateThumbnailWithTransform, kCGImageSourceThumbnailMaxPixelSize];
        let vals = [kCFBooleanTrue, kCFBooleanTrue, num.0];
        let opts = Cf(CFDictionaryCreate(std::ptr::null(), keys.as_ptr(), vals.as_ptr(), 3,
                                         &kCFTypeDictionaryKeyCallBacks as *const c_void, &kCFTypeDictionaryValueCallBacks as *const c_void));
        let img = Cf(CGImageSourceCreateThumbnailAtIndex(src.0, 0, opts.0));
        if img.0.is_null() { return Err("cannot decode image".into()); }
        let (iw, ih) = (CGImageGetWidth(img.0), CGImageGetHeight(img.0));
        let (w, h) = size(iw, ih).unwrap_or((iw, ih));
        let mut rgba = vec![0u8; w * h * 4];
        // draw in the image's own RGB space: no color conversion, the stored values (as llama.cpp's stb_image reads
        // them); other models (gray, CMYK, indexed) are converted to sRGB
        let ics = CGImageGetColorSpace(img.0);
        let cs = if !ics.is_null() && CGColorSpaceGetModel(ics) == 1 { Cf(CFRetain(ics)) } else { Cf(CGColorSpaceCreateWithName(kCGColorSpaceSRGB)) };
        let ctx = Cf(CGBitmapContextCreate(rgba.as_mut_ptr() as *mut c_void, w, h, 8, w * 4, cs.0, K_CGIMAGE_ALPHA_NONE_SKIP_LAST));
        if ctx.0.is_null() { return Err("cannot create bitmap context".into()); }
        let r = CGRect { o: CGPoint { x: 0.0, y: 0.0 }, s: CGSize { w: w as f64, h: h as f64 } };
        CGContextSetRGBFillColor(ctx.0, 1.0, 1.0, 1.0, 1.0);
        CGContextFillRect(ctx.0, r);
        CGContextSetInterpolationQuality(ctx.0, K_CGINTERPOLATION_HIGH);
        CGContextDrawImage(ctx.0, r, img.0);
        drop(ctx);
        let px = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        Ok(Rgb { w, h, px })
    }
}
