import * as fs from "node:fs/promises";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { documentToMarkdown, type PdfPage } from "./pdf-markdown.ts";

/**
 * PDF plumbing for the pdf-reader sub-agent — sources v0 (2026-09): Node
 * ports of the four pdf-reader skill scripts (pdf_info / pdf_extract /
 * pdf_search / pdf_render), on the user-chosen hybrid stack:
 *
 * - TEXT (info / extract / search): pdfjs-dist — pure JS, no native deps.
 *   extract and search read pdf-markdown's Markdown, so words and lines
 *   survive (the raw text items glued "lecture" + "Plants").
 * - RENDER: subagents/headless.ts uses the same pdfjs engine with
 *   @napi-rs/canvas (Skia), in-process — no browser needed.
 *
 * Doctrine (the skill's reading strategy, mirrored in the sub-agent's system
 * prompt): triage with pdf_info FIRST, then size-based strategy — short PDFs
 * render all pages, medium render flagged (math/image-heavy) pages, long
 * ones search for targeted lookups before reading anything at length.
 *
 * These are pure library functions — no model in sight. The pdf-reader
 * agent (pdf-reader.ts) drives them through its own tool loop.
 */

export interface PdfPageInfo {
	page: number;
	text_length: number;
	image_count: number;
	/** Fraction of math-flavored chars — the render-this-page signal (port
	 *  of the skill's unicode-range density heuristic). */
	math_density: number;
}

export interface PdfInfo {
	path: string;
	page_count: number;
	/** Mean chars/page — the size class the strategy branches on. */
	mean_text_length: number;
	pages: PdfPageInfo[];
}

/** Load the legacy pdfjs build (runs headless in plain node, no worker). */
async function loadPdfjs() {
	const pdfjs = await import("pdfjs-dist/legacy/build/pdf.mjs");
	return pdfjs;
}

/** Standard-font data dir (live-smoke finding 2026-09-19: without it pdfjs
 *  warns and falls back on non-embedded standard fonts — Helvetica, Times…).
 *  The node side takes a plain filesystem path, shared by text and rendering.
 *  pdfjs checks endsWith("/") even on Windows: use a literal trailing slash,
 *  NOT path.sep ("\\" on Windows). Node fs accepts this path on every OS. */
export function standardFontsDir(): string {
	return path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "node_modules", "pdfjs-dist", "standard_fonts") + "/";
}

/** pdfjs's bundled WASM image decoders (jbig2.wasm for JBIG2/CCITT fax
 *  and openjpeg.wasm for JPEG 2000; qcms_bg.wasm lives in the same dir).
 *  Without this dir pdfjs cannot load those decoders in node and paints
 *  the images as nothing, so scanned pages render blank. Same trailing
 *  slash rule as standardFontsDir. */
export function pdfWasmDir(): string {
	return path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "node_modules", "pdfjs-dist", "wasm") + "/";
}

async function openDocument(filePath: string, signal?: AbortSignal) {
	signal?.throwIfAborted();
	return openPdfBytes(new Uint8Array(await fs.readFile(filePath)), signal);
}

type PdfLoadingTask = Pick<import("pdfjs-dist/legacy/build/pdf.mjs").PDFDocumentLoadingTask, "promise" | "destroy">;
type PdfTaskLoader = (data: Uint8Array, signal?: AbortSignal) => PdfLoadingTask | Promise<PdfLoadingTask>;

async function loadBytes(data: Uint8Array, signal?: AbortSignal): Promise<PdfLoadingTask> {
	signal?.throwIfAborted();
	const pdfjs = await loadPdfjs();
	signal?.throwIfAborted();
	// The legacy build in plain node runs on a main-thread fake worker (no
	// workerSrc needed); teardown is the loading task's destroy().
	// verbosity 0 = errors only — scanned PDFs (JBIG2 XObjects) otherwise
	// flood the log with per-page warnings (live-smoke finding 2026-09-19).
	return pdfjs.getDocument({ data, standardFontDataUrl: standardFontsDir(), wasmUrl: pdfWasmDir(), verbosity: 0 });
}

/** Open caller-owned bytes (pdfjs may transfer them). The caller owns task destruction. */
export async function openPdfBytes(data: Uint8Array, signal?: AbortSignal, loadTask: PdfTaskLoader = loadBytes) {
	signal?.throwIfAborted();
	const loadingTask = await loadTask(data, signal);
	let destruction: Promise<void> | undefined;
	const destroy = () => destruction ??= Promise.resolve().then(() => loadingTask.destroy()).finally(() => {
		signal?.removeEventListener("abort", onAbort);
	});
	const onAbort = () => { void destroy().catch(() => {}); };
	try {
		// Opening bytes is a cooperative checkpoint. pdfjs's Node fake worker
		// can leave the loading promise pending and reject internally without
		// a handler if destroyed between setup and readiness. Let it settle
		// before destroying, and never expose the opened doc after cancellation.
		const doc = await loadingTask.promise;
		signal?.throwIfAborted();
		signal?.addEventListener("abort", onAbort, { once: true });
		return { doc, task: { destroy } };
	} catch (error) {
		// Failed opens own a loading task too. Cleanup is best effort, without
		// replacing the parse error (or the caller's cancellation reason).
		await destroy().catch(() => {});
		signal?.throwIfAborted();
		throw error;
	}
}

/** Concatenate a page's text items into a body string. */
function itemsToText(items: unknown[]): string {
	let out = "";
	for (const it of items) {
		if (it && typeof it === "object" && "str" in (it as Record<string, unknown>)) {
			const str = (it as { str?: unknown }).str;
			if (typeof str === "string") out += str;
		}
	}
	return out;
}

/** Math-flavored char fraction — the skill's heuristic, verbatim ranges. */
function mathDensity(text: string): number {
	let mathChars = 0;
	for (const c of text) {
		const code = c.codePointAt(0)!;
		if (
			(code >= 0x2200 && code <= 0x22ff) || // Mathematical Operators
			(code >= 0x2100 && code <= 0x214f) || // Letterlike Symbols
			(code >= 0x2190 && code <= 0x21ff) || // Arrows
			(code >= 0x27c0 && code <= 0x27ef) || // Misc Mathematical Symbols-A
			(code >= 0x2980 && code <= 0x29ff) || // Misc Mathematical Symbols-B
			(code >= 0x2a00 && code <= 0x2aff) || // Supplemental Mathematical Operators
			(code >= 0x0370 && code <= 0x03ff) || // Greek
			(code >= 0x1d400 && code <= 0x1d7ff) || // Mathematical Alphanumeric Symbols
			"∫∑∏√∂∇∞≈≠≤≥±×÷∈∉⊂⊃∪∩∧∨¬∀∃∅".includes(c)
		) {
			mathChars++;
		}
	}
	return mathChars / Math.max(text.length, 1);
}

/** Cheap validity probe: getDocument resolves only for parseable PDFs —
 *  no page walk, no text extraction (unlike pdfInfo). The reader's upfront
 *  unreadable-source gate; garbage files throw pdfjs's precise error. */
export async function pdfProbe(filePath: string): Promise<void> {
	const { task } = await openDocument(filePath);
	await task.destroy();
}

/** pdf_info: page count + per-page triage signals. ALWAYS run first.
 *  Cancellation is cooperative: pdfjs work per page is synchronous, so the
 *  signal is observed between pages. */
export async function pdfInfo(filePath: string, options?: { signal?: AbortSignal; pages?: string }): Promise<PdfInfo> {
	const signal = options?.signal;
	const pdfjs = await loadPdfjs(); // OPS constant for the operator-list scan
	const { doc, task } = await openDocument(filePath, signal);
	try {
		return await scanInfo(pdfjs, doc, filePath, options?.pages, signal);
	} finally {
		await task.destroy().catch(() => {});
	}
}

/** The triage scan: only the requested pages (a spec) or every page. page_count
 *  is always the document's; mean_text_length is over the pages scanned. */
async function scanInfo(
	pdfjs: Awaited<ReturnType<typeof loadPdfjs>>,
	doc: Awaited<ReturnType<typeof openDocument>>["doc"],
	filePath: string,
	spec: string | undefined,
	signal: AbortSignal | undefined,
): Promise<PdfInfo> {
	const pages: PdfPageInfo[] = [];
	let totalText = 0;
	const numbers = spec ? parsePageSpec(spec, doc.numPages) : Array.from({ length: doc.numPages }, (_, k) => k + 1);
	for (const i of numbers) {
		signal?.throwIfAborted();
		const page = await doc.getPage(i);
		const content = await page.getTextContent();
		const text = itemsToText(content.items as unknown[]);
		// count page images: paintImageXObject ops in the operator list
		const ops = await page.getOperatorList();
		let imageCount = 0;
		for (const fn of ops.fnArray) {
			if (fn === pdfjs.OPS.paintImageXObject) imageCount++;
		}
		totalText += text.length;
		pages.push({
			page: i,
			text_length: text.length,
			image_count: imageCount,
			math_density: Math.round(mathDensity(text) * 10000) / 10000,
		});
	}
	return {
		path: filePath,
		page_count: doc.numPages,
		mean_text_length: Math.round(totalText / Math.max(numbers.length, 1)),
		pages,
	};
}

/** Documents up to this many pages get the per-page listing; longer ones get
 *  the coverage map instead (the doctrine's own SHORT/MEDIUM ceiling). */
export const PDF_OVERVIEW_MAX_PAGES = 40;

/** A page band of the long-document coverage map. */
export interface PdfBand {
	from: number;
	to: number;
	mean_text_length: number;
	image_pages: number;
}

/** Band size for the coverage map: at least ten pages and a multiple of ten,
 *  so any document yields at most 50 bands and the readout stays bounded. */
export function pdfBandSize(pageCount: number): number {
	return Math.max(10, Math.ceil(pageCount / 50 / 10) * 10);
}

/** Mean text length and picture-bearing pages per band — what stands in for
 *  one line per page once a document is too long to list (issue #144: the
 *  per-page readout of a 1,000-page book does not fit a model's context). */
export function pdfBands(info: PdfInfo, size = pdfBandSize(info.page_count)): PdfBand[] {
	const bands: PdfBand[] = [];
	for (let from = 1; from <= info.page_count; from += size) {
		const to = Math.min(info.page_count, from + size - 1);
		const pages = info.pages.filter((p) => p.page >= from && p.page <= to);
		bands.push({
			from,
			to,
			mean_text_length: Math.round(pages.reduce((n, p) => n + p.text_length, 0) / Math.max(pages.length, 1)),
			image_pages: pages.filter((p) => p.image_count > 0).length,
		});
	}
	return bands;
}

/** Pages worth a look before reading anything at length — math-heavy,
 *  picture-bearing, or too little text to trust (a scan, a garbled
 *  extraction, a figure page). Capped; `more` counts what was left out. */
export function notablePages(info: PdfInfo, cap = 40): { pages: PdfPageInfo[]; more: number } {
	const flagged = info.pages.filter((p) => p.math_density >= 0.03 || p.image_count > 0 || p.text_length < 100);
	return { pages: flagged.slice(0, cap), more: Math.max(0, flagged.length - cap) };
}

/** Parse 'all' | '1-5' | '1,3,7' | '3' into a sorted 1-indexed page list. */
export function parsePageSpec(spec: string, total: number): number[] {
	const trimmed = spec.trim().toLowerCase();
	if (trimmed === "all") return Array.from({ length: total }, (_, i) => i + 1);
	const pages = new Set<number>();
	for (const part of spec.split(",")) {
		const p = part.trim();
		if (!p) continue;
		if (p.includes("-")) {
			const [startRaw, endRaw] = p.split("-", 2) as [string, string];
			const start = Math.max(1, parseInt(startRaw, 10));
			const end = Math.min(total, parseInt(endRaw, 10));
			for (let pg = start; pg <= end; pg++) pages.add(pg);
		} else {
			const pg = parseInt(p, 10);
			if (pg >= 1 && pg <= total) pages.add(pg);
		}
	}
	return [...pages].sort((a, b) => a - b);
}

export type PdfConversion =
	| { kind: "converted"; pages: PdfPage[] }
	| { kind: "too-long"; pageCount: number }
	/** Broken, encrypted, or not a PDF at all: pdfjs could not read it. */
	| { kind: "unreadable" };

function isAbortError(error: unknown): boolean {
	return error instanceof Error && error.name === "AbortError";
}

/** Server-internal loading-task seam for lifecycle tests, not a plugin capability.
 * Both injected and default loaders use the same conversion and cleanup path. */
export function createPdfConverter(loadTask: PdfTaskLoader = loadBytes) {
	return async (data: Uint8Array, maxPages: number, options?: { signal?: AbortSignal }): Promise<PdfConversion> => {
		const signal = options?.signal;
		let opened: Awaited<ReturnType<typeof openPdfBytes>> | undefined;
		let result: PdfConversion | undefined;
		let failure: unknown;
		try {
			opened = await openPdfBytes(data, signal, loadTask);
			signal?.throwIfAborted();
			result = opened.doc.numPages > maxPages
				? { kind: "too-long", pageCount: opened.doc.numPages }
				: { kind: "converted", pages: await documentToMarkdown(opened.doc, undefined, signal) };
		} catch (error) {
			failure = error;
		} finally {
			try {
				await opened?.task.destroy();
			} catch (error) {
				if (!signal?.aborted && !isAbortError(failure)) throw error;
			}
		}
		// Also observe aborts arriving during final teardown. Never disguise
		// cancellation as a corrupt PDF, even when destroy rejects on abort.
		signal?.throwIfAborted();
		if (isAbortError(failure)) throw failure;
		return result ?? { kind: "unreadable" };
	};
}

const defaultPdfConverter = createPdfConverter();

/** An uploaded PDF's pages as Markdown (the notes import's door). The page
 * cap is checked before any page is read. Cancellation is cooperative: pdfjs's
 * Node fake worker cannot interrupt synchronous parsing/formatting. The promise
 * waits for opening/conversion and best-effort destruction, not a hard deadline. */
export async function convertPdf(data: Uint8Array, maxPages: number, options?: { signal?: AbortSignal }): Promise<PdfConversion> {
	return defaultPdfConverter(data, maxPages, options);
}

/** A page's Markdown, or "" for a page with no text (the agent renders those). */
function pageMarkdown(page: PdfPage): string {
	return page.kind === "text" ? page.markdown : "";
}

/** pdf_extract: Markdown of the requested pages, `--- Page N ---` headed. */
export async function pdfExtract(
	filePath: string,
	pageSpec: string,
	options?: { signal?: AbortSignal; maxChars?: number },
): Promise<string> {
	const signal = options?.signal;
	const { doc, task } = await openDocument(filePath, signal);
	try {
		const pages = parsePageSpec(pageSpec, doc.numPages);
		if (pages.length === 0) return "No pages selected — page spec matched nothing.";
		if (options?.maxChars === undefined) {
			const converted = await documentToMarkdown(doc, pages, signal);
			return converted.map((page) => `--- Page ${page.number} ---\n${pageMarkdown(page)}`).join("\n");
		}
		// Capped: convert page by page and stop once the cap is passed, so a
		// 1,000-page spec never converts the book to fill a few thousand chars.
		// The caller truncates the (slightly over) result at the cap.
		const parts: string[] = [];
		let size = 0;
		for (const n of pages) {
			signal?.throwIfAborted();
			const [page] = await documentToMarkdown(doc, [n], signal);
			const part = `--- Page ${page!.number} ---\n${pageMarkdown(page!)}`;
			parts.push(part);
			size += part.length + 1;
			if (size > options.maxChars) break;
		}
		return parts.join("\n");
	} finally {
		await task.destroy().catch(() => {});
	}
}

export interface PdfSearchHit {
	page: number;
	line: number;
	/** contextLines around the hit, `>>>` marking the hit line. */
	context: string;
}

export interface PdfSearchResult {
	hits: PdfSearchHit[];
	/** Markdown of the pages the scan reached (a hit's full page without a
	 *  second pass). A capped search holds only the pages it scanned. */
	pageTexts: Map<number, string>;
	/** The hit or byte cap stopped the scan before the last page, so more
	 *  hits may exist. */
	truncated: boolean;
}

/** Search result ceilings: a scan stops at whichever it reaches first, so a
 *  hit-heavy query against a whole book cannot fill the model's context (or
 *  run the whole document's conversion) before returning. */
const SEARCH_MAX_HITS = 200;
const SEARCH_MAX_BYTES = 32 * 1024;

/** pdf_search: keyword/regex with context lines, over the whole document or a
 *  page spec. Pages convert one at a time — a long document is never held in
 *  memory whole — and the scan stops at the hit/byte cap. Cancellation is
 *  cooperative between pages. */
export async function pdfSearch(
	filePath: string,
	query: string,
	opts?: { contextLines?: number; literal?: boolean; pages?: string; signal?: AbortSignal },
): Promise<PdfSearchResult> {
	const signal = opts?.signal;
	const { doc, task } = await openDocument(filePath, signal);
	try {
		return await searchDocument(doc, query, opts, signal);
	} finally {
		await task.destroy().catch(() => {});
	}
}

async function searchDocument(
	doc: Awaited<ReturnType<typeof openDocument>>["doc"],
	query: string,
	opts: { contextLines?: number; literal?: boolean; pages?: string } | undefined,
	signal: AbortSignal | undefined,
): Promise<PdfSearchResult> {
	const contextLines = opts?.contextLines ?? 3;
	let pattern: RegExp;
	if (opts?.literal) {
		pattern = new RegExp(escapeRegex(query), "i");
	} else {
		try {
			pattern = new RegExp(query, "i");
		} catch (err) {
			throw new Error(`Invalid regex: ${(err as Error).message}`);
		}
	}
	const numbers = opts?.pages
		? parsePageSpec(opts.pages, doc.numPages)
		: Array.from({ length: doc.numPages }, (_, i) => i + 1);
	const hits: PdfSearchHit[] = [];
	const pageTexts = new Map<number, string>();
	let bytes = 0;
	for (const i of numbers) {
		signal?.throwIfAborted();
		const [page] = await documentToMarkdown(doc, [i], signal);
		const text = pageMarkdown(page!);
		pageTexts.set(i, text);
		const lines = text.split("\n");
		for (let ln = 0; ln < lines.length; ln++) {
			if (!pattern.test(lines[ln]!)) continue;
			const start = Math.max(0, ln - contextLines);
			const end = Math.min(lines.length, ln + contextLines + 1);
			const context = lines
				.slice(start, end)
				.map((l, j) => `${start + j === ln ? ">>>" : "   "} ${l}`)
				.join("\n");
			// The `=== Page N, line L ===` header rides each hit into the context.
			const size = Buffer.byteLength(context, "utf-8") + 32;
			if (hits.length >= SEARCH_MAX_HITS || bytes + size > SEARCH_MAX_BYTES) {
				return { hits, pageTexts, truncated: true };
			}
			bytes += size;
			hits.push({ page: i, line: ln + 1, context });
		}
	}
	return { hits, pageTexts, truncated: false };
}

function escapeRegex(s: string): string {
	return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Where rendered pages land (mirrors the skill's /tmp convention). */
export function renderDir(filePath: string): string {
	// FNV-1a short hash of the absolute path — stable per file, no deps.
	const abs = path.resolve(filePath);
	let h = 0x811c9dc5;
	for (let i = 0; i < abs.length; i++) {
		h ^= abs.charCodeAt(i);
		h = Math.imul(h, 0x01000193) >>> 0;
	}
	return path.join("/tmp", `lh-pdf-${h.toString(16).padStart(8, "0")}`);
}