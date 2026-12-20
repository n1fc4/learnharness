// Ported from @earendil-works/pi-coding-agent 1.1.0, dist/utils/image-resize-core.js (MIT).
// Runtime .mjs resources stay unbundled for Next's Node/Electron worker packaging.
import { applyExifOrientation } from "./exif-orientation.mjs";
import { loadPhoton } from "./photon.mjs";
/**
 * Tag on image resize worker replies. Node can post its own messages on the worker channel
 * (for example `{ "watch:require": [...] }` under `node --watch`), so replies must be identifiable.
 */
export const IMAGE_RESIZE_WORKER_RESPONSE_TYPE = "pi:image-resize-response";
// 4.5MB of base64 payload. Provides headroom below Anthropic's 5MB limit.
const DEFAULT_MAX_BYTES = 4.5 * 1024 * 1024;
const DEFAULT_OPTIONS = {
    maxWidth: 2000,
    maxHeight: 2000,
    maxBytes: DEFAULT_MAX_BYTES,
    jpegQuality: 80,
    preferSmallerEncoding: false,
};
/** JPEG has no alpha: photon drops it, so transparent pixels turn opaque black
 *  and dark-on-transparent diagrams become unreadable. */
function hasTransparency(image) {
    const pixels = image.get_raw_pixels();
    for (let i = 3; i < pixels.length; i += 4) {
        if (pixels[i] !== 255) {
            return true;
        }
    }
    return false;
}
function encodeCandidate(buffer, mimeType) {
    const data = Buffer.from(buffer).toString("base64");
    return {
        data,
        encodedSize: Buffer.byteLength(data, "utf-8"),
        mimeType,
    };
}
/**
 * Resize an image to fit within the specified max dimensions and encoded file size.
 * Returns null if the image cannot be resized below maxBytes.
 *
 * Uses Photon (Rust/WASM) for image processing. If Photon is not available,
 * returns null.
 *
 * Strategy for staying under maxBytes:
 * 1. First resize to maxWidth/maxHeight
 * 2. Try PNG first, then JPEG qualities in insertion order (first under cap wins)
 * 3. If still too large, try the remaining JPEG qualities
 * 4. If still too large, progressively reduce dimensions until 1x1
 *
 * `preferSmallerEncoding` keeps the same candidates and dimensions but keeps
 * the smaller of PNG and one JPEG at the configured quality instead of the
 * first fit. Only when those two are over the cap does it fall down the
 * remaining quality steps, keeping the smallest that fits. Callers opt in per
 * provider; the default stays Pi's PNG-first contract.
 */
export async function resizeImageInProcess(inputBytes, mimeType, options) {
    const opts = { ...DEFAULT_OPTIONS, ...options };
    const inputBase64Size = Math.ceil(inputBytes.byteLength / 3) * 4;
    const photon = await loadPhoton();
    if (!photon) {
        return null;
    }
    let image;
    try {
        const rawImage = photon.PhotonImage.new_from_byteslice(inputBytes);
        image = applyExifOrientation(photon, rawImage, inputBytes);
        if (image !== rawImage)
            rawImage.free();
        const originalWidth = image.get_width();
        const originalHeight = image.get_height();
        const format = mimeType.split("/")[1] ?? "png";
        // Check if already within all limits (dimensions AND encoded size)
        if (originalWidth <= opts.maxWidth && originalHeight <= opts.maxHeight && inputBase64Size < opts.maxBytes) {
            const unchanged = {
                data: Buffer.from(inputBytes).toString("base64"),
                mimeType: mimeType || `image/${format}`,
                originalWidth,
                originalHeight,
                width: originalWidth,
                height: originalHeight,
                wasResized: false,
            };
            if (!opts.preferSmallerEncoding || hasTransparency(image)) {
                return unchanged;
            }
            // The same pixels as PNG and as one JPEG, at the same dimensions;
            // keep whichever is smaller, but never more than the input already
            // carried, so the preference can never inflate a request.
            const smaller = tryEncodings(originalWidth, originalHeight, [opts.jpegQuality])
                .reduce((best, candidate) => candidate.encodedSize < best.encodedSize ? candidate : best);
            if (smaller.encodedSize >= inputBase64Size) {
                return unchanged;
            }
            return { ...unchanged, data: smaller.data, mimeType: smaller.mimeType };
        }
        // Calculate initial dimensions respecting max limits
        let targetWidth = originalWidth;
        let targetHeight = originalHeight;
        if (targetWidth > opts.maxWidth) {
            targetHeight = Math.round((targetHeight * opts.maxWidth) / targetWidth);
            targetWidth = opts.maxWidth;
        }
        if (targetHeight > opts.maxHeight) {
            targetWidth = Math.round((targetWidth * opts.maxHeight) / targetHeight);
            targetHeight = opts.maxHeight;
        }
        function tryEncodings(width, height, jpegQualities) {
            const resized = photon.resize(image, width, height, photon.SamplingFilter.Lanczos3);
            try {
                const candidates = [encodeCandidate(resized.get_bytes(), "image/png")];
                for (const quality of jpegQualities) {
                    candidates.push(encodeCandidate(resized.get_bytes_jpeg(quality), "image/jpeg"));
                }
                return candidates;
            }
            finally {
                resized.free();
            }
        }
        const qualitySteps = Array.from(new Set([opts.jpegQuality, 85, 70, 55, 40]));
        let transparent;
        let currentWidth = targetWidth;
        let currentHeight = targetHeight;
        while (true) {
            const candidates = tryEncodings(currentWidth, currentHeight, qualitySteps);
            // First fit keeps Pi's native PNG-first contract. The opt-in
            // preference compares PNG with one JPEG at the configured quality,
            // and only walks the remaining qualities when both are over cap;
            // the smallest of those that fit is then taken.
            let chosen;
            if (opts.preferSmallerEncoding && !(transparent ??= hasTransparency(image))) {
                for (const candidate of candidates.slice(0, 2)) {
                    if (candidate.encodedSize < opts.maxBytes && (!chosen || candidate.encodedSize < chosen.encodedSize)) {
                        chosen = candidate;
                    }
                }
                if (!chosen) {
                    for (const candidate of candidates.slice(2)) {
                        if (candidate.encodedSize < opts.maxBytes && (!chosen || candidate.encodedSize < chosen.encodedSize)) {
                            chosen = candidate;
                        }
                    }
                }
            }
            else {
                chosen = candidates.find((candidate) => candidate.encodedSize < opts.maxBytes);
            }
            if (chosen) {
                return {
                    data: chosen.data,
                    mimeType: chosen.mimeType,
                    originalWidth,
                    originalHeight,
                    width: currentWidth,
                    height: currentHeight,
                    wasResized: true,
                };
            }
            if (currentWidth === 1 && currentHeight === 1) {
                break;
            }
            const nextWidth = currentWidth === 1 ? 1 : Math.max(1, Math.floor(currentWidth * 0.75));
            const nextHeight = currentHeight === 1 ? 1 : Math.max(1, Math.floor(currentHeight * 0.75));
            if (nextWidth === currentWidth && nextHeight === currentHeight) {
                break;
            }
            currentWidth = nextWidth;
            currentHeight = nextHeight;
        }
        return null;
    }
    catch {
        return null;
    }
    finally {
        if (image) {
            image.free();
        }
    }
}
