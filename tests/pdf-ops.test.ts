/**
 * pdf-ops (sources v0) — the pdfjs text layer against a committed fixture
 * (tests/fixtures/sample-3page.pdf: 3 pages, distinct subjects, "force" on
 * page 2 only). The render path (headless Chrome) is covered by the
 * pdf-reader loop tests via the headlessOverride fake.
 */
import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { after, describe, it } from "node:test";
import {
	notablePages,
	parsePageSpec,
	pdfBands,
	pdfBandSize,
	pdfExtract,
	pdfInfo,
	pdfProbe,
	pdfSearch,
	type PdfInfo,
} from "../src/agent/subagents/pdf-ops.ts";
import { tinyPdf } from "./helpers/tiny-pdf.ts";

const FIXTURE = path.join(import.meta.dirname, "fixtures", "sample-3page.pdf");

describe("pdf-ops — the pdfjs text layer", () => {
	it("pdfInfo triages every page (count, text lengths, image counts, math density)", async () => {
		const info = await pdfInfo(FIXTURE);
		assert.equal(info.page_count, 3);
		assert.equal(info.pages.length, 3);
		assert.equal(info.pages[0]!.page, 1);
		assert.ok(info.pages.every((p) => p.text_length > 0));
		assert.ok(info.mean_text_length > 0);
		// fixture has no images
		assert.ok(info.pages.every((p) => p.image_count === 0));
	});

	it("pdfExtract heads pages and honors the spec", async () => {
		const two = await pdfExtract(FIXTURE, "1-2");
		assert.match(two, /^--- Page 1 ---/);
		assert.match(two, /--- Page 2 ---/);
		assert.ok(!two.includes("--- Page 3 ---"), "page 3 not requested");
		assert.match(two, /Calculus/);
		const picks = await pdfExtract(FIXTURE, "1,3");
		assert.match(picks, /--- Page 1 ---/);
		assert.ok(!picks.includes("--- Page 2 ---"));
		assert.match(picks, /Chemistry/);
	});

	it("pdfSearch finds hits with page/line + context, literal and regex", async () => {
		const lit = await pdfSearch(FIXTURE, "force", { literal: true });
		assert.equal(lit.hits.length, 1);
		assert.equal(lit.hits[0]!.page, 2);
		assert.match(lit.hits[0]!.context, />>> /);
		// regex with case-insensitivity
		const re = await pdfSearch(FIXTURE, "H2O|water");
		assert.equal(re.hits.length, 1);
		assert.equal(re.hits[0]!.page, 3);
		// no-hit silence
		const none = await pdfSearch(FIXTURE, "zymurgy", { literal: true });
		assert.equal(none.hits.length, 0);
		// invalid regex throws the skill's error shape
		await assert.rejects(() => pdfSearch(FIXTURE, "([unclosed"), /Invalid regex/);
	});

	it("pdfExtract and pdfSearch see lines and separate words, not one glued string per page", async () => {
		const file = path.join(os.tmpdir(), `pdf-ops-lines-${process.pid}.pdf`);
		fs.writeFileSync(file, tinyPdf([{
			runs: [
				{ text: "Week 3 lecture", x: 72, y: 700, size: 20 },
				{ text: "Plants make sugar.", x: 72, y: 660 },
				{ text: "Animals eat plants.", x: 72, y: 600 },
			],
		}]));
		try {
			assert.equal(await pdfExtract(file, "1"), "--- Page 1 ---\n# Week 3 lecture\n\nPlants make sugar.\n\nAnimals eat plants.");
			const { hits } = await pdfSearch(file, "Animals", { literal: true, contextLines: 0 });
			assert.equal(hits.length, 1);
			assert.equal(hits[0]!.context, ">>> Animals eat plants.");
		} finally {
			fs.rmSync(file, { force: true });
		}
	});

	it("search retains repeated numeric margin statements and extraction preserves word breaks", async () => {
		const file = path.join(os.tmpdir(), `pdf-ops-preserved-${process.pid}.pdf`);
		fs.writeFileSync(file, tinyPdf([5, 10].map((dose) => ({ runs: [
			{ text: `Dose ${dose} mg`, x: 72, y: 730 },
			{ text: "A cognitive-", x: 72, y: 600 },
			{ text: "behavioral example", x: 72, y: 588 },
			{ text: "Dose 5 mg", x: 72, y: 500 },
		] }))));
		try {
			const text = await pdfExtract(file, "all");
			assert.match(text, /Dose 10 mg/);
			assert.match(text, /cognitive-\n\nbehavioral example/);
			const { hits } = await pdfSearch(file, "Dose 5 mg", { literal: true, contextLines: 0 });
			assert.deepEqual(hits.map((hit) => hit.page), [1, 1, 2]);
			assert.ok(hits.every((hit) => hit.context === ">>> Dose 5 mg"));
			assert.match(await pdfExtract(file, "1"), /Dose 5 mg/);
		} finally {
			fs.rmSync(file, { force: true });
		}
	});

	it("a heterogeneous-font page has identical search lines and selected/full extraction order", async () => {
		const file = path.join(os.tmpdir(), `pdf-ops-selection-${process.pid}.pdf`);
		fs.writeFileSync(file, tinyPdf([
			{ runs: Array.from({ length: 6 }, (_, i) => ({ text: `Ordinary prose line ${i} dominates the document's font statistics.`, x: 72, y: 700 - i * 12 })) },
			{ runs: [
				{ text: "Baseline", x: 72, y: 600, size: 24 },
				{ text: "Caveat", x: 72, y: 560, size: 24 },
				{ text: "Experimental conditions", x: 72, y: 720, size: 44 },
			] },
		]));
		try {
			const selected = await pdfExtract(file, "2");
			const full = await pdfExtract(file, "all");
			assert.equal(selected, `--- Page 2 ---\n${full.split("--- Page 2 ---\n")[1]}`);
			const { hits, pageTexts } = await pdfSearch(file, "Baseline", { literal: true, contextLines: 0 });
			assert.equal(hits.length, 1);
			assert.equal(hits[0]!.page, 2);
			assert.equal(hits[0]!.line, 3);
			assert.equal(selected.split("\n").slice(1)[hits[0]!.line - 1], "Baseline");
			assert.equal(selected, `--- Page 2 ---\n${pageTexts.get(2)}`);
		} finally {
			fs.rmSync(file, { force: true });
		}
	});

	it("pdfProbe accepts the fixture and rejects garbage", async () => {
		await pdfProbe(FIXTURE); // resolves
		const garbage = path.join(import.meta.dirname, "fixtures", "not-a-pdf.txt");
		await assert.rejects(() => pdfProbe(garbage));
	});

	it("parsePageSpec: all / ranges / lists / clamping", () => {
		assert.deepEqual(parsePageSpec("all", 3), [1, 2, 3]);
		assert.deepEqual(parsePageSpec("1-5", 3), [1, 2, 3]);
		assert.deepEqual(parsePageSpec("1,3,7", 3), [1, 3]);
		assert.deepEqual(parsePageSpec("3", 3), [3]);
		assert.deepEqual(parsePageSpec(" 2 , 1 ", 3), [1, 2]);
	});
});


describe("pdf-ops — bounded search and cancellation (issue #144)", () => {
	const scratch: string[] = [];
	function fixturePages(name: string, pages: Parameters<typeof tinyPdf>[0]): string {
		const file = path.join(os.tmpdir(), `pdf-ops-${name}-${process.pid}.pdf`);
		fs.writeFileSync(file, tinyPdf(pages));
		scratch.push(file);
		return file;
	}
	after(() => {
		for (const file of scratch) fs.rmSync(file, { force: true });
	});

	it("pdfSearch honors a pages spec and keeps only the scanned pages' text", async () => {
		assert.equal((await pdfSearch(FIXTURE, "force", { literal: true, pages: "1" })).hits.length, 0);
		const narrowed = await pdfSearch(FIXTURE, "force", { literal: true, pages: "2" });
		assert.deepEqual(narrowed.hits.map((hit) => hit.page), [2]);
		assert.deepEqual([...narrowed.pageTexts.keys()], [2], "a page spec scans only its pages");
		assert.equal(narrowed.truncated, false);
		assert.equal((await pdfSearch(FIXTURE, "force", { literal: true })).truncated, false);
	});

	it("pdfSearch stops at the hit cap instead of reading out a whole book", async () => {
		const file = fixturePages("hit-cap", Array.from({ length: 60 }, () => ({
			runs: Array.from({ length: 4 }, (_, i) => ({ text: `target line ${i}`, x: 72, y: 700 - i * 12 })),
		})));
		const result = await pdfSearch(file, "target", { literal: true, contextLines: 0 });
		assert.equal(result.hits.length, 200, "the hit cap bounds the result");
		assert.equal(result.truncated, true, "and the caller is told more hits may exist");
		assert.ok(result.pageTexts.size < 60, "the scan stopped before the last page");
	});

	it("pdfSearch stops at the byte cap when hit contexts are long", async () => {
		// 12 pages x 12 matching lines, each hit carrying 8 lines of context on both sides.
		const file = fixturePages("byte-cap", Array.from({ length: 12 }, () => ({
			runs: Array.from({ length: 12 }, (_, i) => ({ text: `target filler words filling out line ${i} of the page`, x: 72, y: 700 - i * 12 })),
		})));
		const result = await pdfSearch(file, "target", { literal: true, contextLines: 8 });
		assert.ok(result.hits.length < 144, `expected an early stop, got ${result.hits.length} hits`);
		assert.ok(result.hits.length < 200, "stopped by bytes, not by the hit cap");
		assert.equal(result.truncated, true);
	});

	it("info, extract and search stop on an aborted signal", async () => {
		const aborted = AbortSignal.abort();
		await assert.rejects(() => pdfInfo(FIXTURE, { signal: aborted }), { name: "AbortError" });
		await assert.rejects(() => pdfExtract(FIXTURE, "1", { signal: aborted }), { name: "AbortError" });
		await assert.rejects(() => pdfSearch(FIXTURE, "force", { literal: true, signal: aborted }), { name: "AbortError" });
	});

	it("pdfInfo with a pages spec scans only that region; pdfExtract with maxChars stops early", async () => {
		const file = fixturePages("scoped", Array.from({ length: 30 }, (_, p) => ({
			runs: [{ text: `Page ${p + 1} body text`, x: 72, y: 700 }],
		})));
		const info = await pdfInfo(file, { pages: "5-7" });
		assert.equal(info.page_count, 30);
		assert.deepEqual(info.pages.map((p) => p.page), [5, 6, 7]);
		const capped = await pdfExtract(file, "all", { maxChars: 100 });
		assert.ok(capped.includes("--- Page 1 ---") && !capped.includes("--- Page 30 ---"), "stopped well before the last page");
		assert.ok(capped.length < 400);
		assert.equal((await pdfExtract(file, "1-3", { maxChars: 10_000 })).split("--- Page").length - 1, 3);
	});

	it("the long-document readout stays bounded: bands and capped notable pages", () => {
		assert.equal(pdfBandSize(41), 10);
		assert.equal(pdfBandSize(120), 10);
		assert.equal(pdfBandSize(1000), 20, "a 1000-page book maps to 50 bands of 20");
		const pages = Array.from({ length: 1000 }, (_, i) => ({
			page: i + 1,
			text_length: 1800,
			image_count: i % 100 === 4 ? 2 : 0,
			math_density: i % 100 === 9 ? 0.05 : 0,
		}));
		const info: PdfInfo = { path: "book.pdf", page_count: 1000, mean_text_length: 1800, pages };
		const bands = pdfBands(info);
		assert.equal(bands.length, 50);
		assert.deepEqual(bands[0], { from: 1, to: 20, mean_text_length: 1800, image_pages: 1 });
		assert.deepEqual(bands.at(-1), { from: 981, to: 1000, mean_text_length: 1800, image_pages: 0 });
		const notable = notablePages(info);
		assert.equal(notable.pages.length, 20, "picture and math pages only");
		assert.equal(notable.more, 0);
		// Thin text everywhere (a scan): the list is capped and the remainder counted.
		const scanned: PdfInfo = {
			path: "scan.pdf",
			page_count: 120,
			mean_text_length: 5,
			pages: pages.slice(0, 120).map((p) => ({ ...p, text_length: 5, math_density: 0, image_count: 0 })),
		};
		const thin = notablePages(scanned);
		assert.equal(thin.pages.length, 40);
		assert.equal(thin.more, 80);
	});
});
