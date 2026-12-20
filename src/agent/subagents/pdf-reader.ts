import { randomUUID } from "node:crypto";
import type { AgentEvent, AgentMessage, AgentTool } from "@earendil-works/pi-agent-core";
import { createAppAgent } from "../app-agent.ts";
import type { AssistantMessage, Message, ToolResultMessage, Usage, Tool } from "@earendil-works/pi-ai";
import { normalizeContext } from "@earendil-works/pi-ai";
import { processImage, type ProcessImageResult } from "../image-processing/index.ts";
import { Type } from "typebox";
import { resolveSourcePath } from "../tools/fs-shared.ts";
import { APP_IDENTITY, piEngineFor, type PiEngine, type ThinkingLevel } from "../models.ts";
import { ANTIGRAVITY_PROVIDER } from "../antigravity/constants.ts";
import { closeLiveAcpSession, commitLiveAcpSession, type RunAcpBinary } from "../antigravity/acp-agent.ts";
import { providerEventObserver, type ProviderEventObserver } from "../provider-events.ts";
import { backgroundCaptureStream, createBackgroundCapture, type BackgroundCapture } from "../background-capture.ts";
import { acquireNativeWorkerRequest, createWorkerRequestScope } from "../worker-request-admission.ts";
import type { PdfResult, PdfToolInput } from "../../core/contracts.ts";
import { getHeadless, type HeadlessApi } from "./headless.ts";
import {
	notablePages,
	pdfBands,
	pdfExtract,
	pdfInfo,
	pdfProbe,
	pdfSearch,
	PDF_OVERVIEW_MAX_PAGES,
	type PdfPageInfo,
} from "./pdf-ops.ts";

/**
 * The pdf-reader sub-agent (sources v0, 2026-09): reads a learner-provided
 * PDF on the teacher's behalf — a hand-rolled loop like the visual-maker's
 * (image-in-the-loop can't ride the execute-tool plumbing: rendered pages
 * are shown to THIS agent's eyes, never delivered onward — user-decided).
 *
 * System prompt = the pdf-reader skill's reading doctrine, verbatim in
 * strategy: triage with pdf_info FIRST, then size-based strategy — short
 * PDFs render all pages, medium render flagged (math/image-heavy) pages,
 * long ones search for targeted lookups before reading anything at length.
 *
 * Its final text IS the brief (researcher idiom), with (p. N) citations;
 * runPdfJob wraps it into PdfResult with pagesConsulted tracked by the loop.
 */

const INSTRUCTIONS = `You are a PDF reading specialist. You work for a teacher agent inside a learning
application: given a PDF path and a question, read the document on the teacher's behalf and
produce a focused brief that the teacher can teach from, with page citations.

You operate in an isolated context. The task gives you the PDF path and the question — that is
everything you know.

Reading doctrine — always in this order:
1. TRIAGE FIRST: call pdf_info. It returns page count and mean text length, and for a long document
   a coverage map of page bands plus the notable pages (math-heavy, picture-heavy or thin text)
   instead of a line per page; pass pages to pdf_info when you need the per-page signals of one
   region. Never read or render anything before this.
2. Pick a strategy by document size:
   - SHORT (≤ 10 pages): extract the full text; render every page that has meaningful
     math_density or images (you read equations and diagrams visually, not as extracted text).
   - MEDIUM (11-40 pages): extract promising pages; render only flagged pages (math- or
     image-heavy, or where extraction looks thin).
   - LONG (> 40 pages): work from the coverage map and the notable pages. Give pdf_search a pages
     spec when you know the region (a named chapter, a section the question points at), then
     extract the pages that hit. A whole-document search is for when you have no region to start
     from — never read a long document front-to-back.
3. When the extracted text of a page looks math- or diagram-heavy, or garbled, RENDER that
   page and read it visually before drawing conclusions from it.
4. Render DPI guidance: 100 for text-dominant pages, 150 the default, 200 for dense small
   print (math details, fine diagrams).

Tool outputs may be error strings (file unreadable, invalid regex, no hits). Adapt: narrow the
page spec, change the query, lower DPI. pdf_search stops at a hit cap and says so — narrow the
pages spec or the query instead of re-running it whole. If the document genuinely cannot answer
the question, say so in the brief instead of inventing content.

Your FINAL assistant message is your entire deliverable — it must stand alone, in this format:
2-6 sentences (or short sections) answering the teacher's question from the document, each
claim cited as (p. N). End with a line "Pages consulted: N, N, …" listing every page you
extracted or rendered.`;

/** Rendered pages per pdf_render call — the skill renders selectively; a
 *  batch cap keeps one over-eager call from flooding the vision context. */
const RENDER_BATCH_CAP = 6;
/** Extract output ceiling — narrow the spec instead of dumping a book. */
const EXTRACT_CAP = 24_000;

export interface PdfReaderOptions {
	engine?: PiEngine;
	abortSignal?: AbortSignal;
	onUsage?: (usage: Usage) => void;
	onActivity?: (line: string) => void;
	headless?: HeadlessApi;
	/** Optional assistant-turn cap; omitted = no turn-count limit. */
	maxIterations?: number;
	/** Debug: raw provider-event recording key (LH_PROVIDER_EVENTS=1). */
	chatId?: string;
	/** Test seam for Antigravity ACP pdf-reader runs. */
	runAcp?: RunAcpBinary;
}

export interface PdfReaderInput extends PdfToolInput {}

/** The wire declarations (pi-ai Tool, TypeBox parameters). This loop owns
 *  execution itself — pdf_info/pdf_extract run via the plain pdfInfoText/
 *  pdfExtractText bodies below, pdf_search/pdf_render dispatch inline in
 *  the loop (search hits must join the citation set; renders feed the
 *  image-in-the-loop message) — so the declarations carry no execute.
 *  dpi/context_lines/literal carry the old zod `.default()`s as schema
 *  descriptions + loop-side ??-fills (the loop reads them via numOr). */
export function createPdfTools(_pdfPath: string): Record<string, Tool> {
	return {
		pdf_info: {
			name: "pdf_info",
			description:
				"Metadata + triage signals for the PDF (page count, text length, image count, math density). ALWAYS call this first. A long document gets a coverage map of page bands and its notable pages; pass pages for one region's per-page signals.",
			parameters: Type.Object({
				pages: Type.Optional(
					Type.String({ description: "Optional page spec ('1-5', '1,3,7') for per-page signals of one region" }),
				),
			}),
		},
		pdf_extract: {
			name: "pdf_extract",
			description: "Extract text from pages (spec: 'all', '1-5', '1,3,7', '3'). Use pdf_info first; narrow the spec for big documents.",
			parameters: Type.Object({
				pages: Type.String({ description: "Page spec, e.g. 'all', '1-5', '1,3,7'" }),
			}),
		},
		pdf_render: {
			name: "pdf_render",
			description:
				"Render pages to images and show them to you for visual reading (equations, diagrams, layout). DPI: 100 text, 150 default, 200 dense small print. Max 6 pages per call.",
			parameters: Type.Object({
				pages: Type.String({ description: "Page spec, e.g. '1-3' or '2,5,8'" }),
				dpi: Type.Optional(
					Type.Integer({ minimum: 72, maximum: 300, description: "Render DPI (100 text / 150 default / 200 dense)" }),
				),
			}),
		},
		pdf_search: {
			name: "pdf_search",
			description:
				"Search the PDF's text by keyword or regex (case-insensitive); returns hits with context lines. Pass pages to search one region of a long document. Stops at a hit cap and says so.",
			parameters: Type.Object({
				query: Type.String({ description: "Keyword or regex" }),
				pages: Type.Optional(
					Type.String({ description: "Optional page spec ('1-5', '210-354'); omit to search the whole document" }),
				),
				context_lines: Type.Optional(
					Type.Integer({ minimum: 0, maximum: 8, description: "Context lines around each hit (default 3)" }),
				),
				literal: Type.Optional(Type.Boolean({ description: "true = treat the query literally (no regex; default false)" })),
			}),
		},
	};
}

/** pdf_info's body (the loop's dispatch target): the triage readout. A short
 *  document lists every page; a long one gets a bounded coverage map plus its
 *  notable pages (issue #144: one line per page of a 1,000-page book overruns
 *  a model's context before the reader can read anything). */
const INFO_LISTING_CAP = 100;

function pageLine(p: PdfPageInfo): string {
	return `p${p.page}: len=${p.text_length} img=${p.image_count} math=${p.math_density.toFixed(2)}`;
}

async function pdfInfoText(pdfPath: string, pagesSpec: string | undefined, signal?: AbortSignal): Promise<string> {
	const info = await pdfInfo(pdfPath, { signal });
	const header = [`File: ${info.path}`, `Pages: ${info.page_count} (mean text length/page: ${info.mean_text_length})`];
	if (pagesSpec) {
		const wanted = pagesSpec.trim().toLowerCase() === "all"
			? info.pages.map((p) => p.page)
			: specNumbers(pagesSpec, info.page_count);
		if (wanted.length === 0) return [...header, "No pages selected — page spec matched nothing."].join("\n");
		const shown = wanted.slice(0, INFO_LISTING_CAP);
		const byPage = new Map(info.pages.map((p) => [p.page, p]));
		const lines = shown.flatMap((n) => {
			const page = byPage.get(n);
			return page ? [pageLine(page)] : [];
		});
		if (wanted.length > shown.length)
			lines.push(`[showing pages ${shown[0]}-${shown[shown.length - 1]} of ${wanted.length} requested — narrow the spec.]`);
		return [...header, ...lines].join("\n");
	}
	if (info.page_count <= PDF_OVERVIEW_MAX_PAGES) return [...header, ...info.pages.map(pageLine)].join("\n");
	const bands = pdfBands(info);
	const notable = notablePages(info);
	const thin = bands.filter((b) => b.mean_text_length < 100);
	const lines = [
		...header,
		`Long document: a per-page listing would not fit, so this is a coverage map of ${bands.length} page bands. Pass pages='210-354' to pdf_info for one region's per-page signals.`,
		"Coverage (mean chars/page, pages drawing pictures):",
		...bands.map((b) => `p${b.from}-${b.to}: ${b.mean_text_length} chars/page, ${b.image_pages} with pictures`),
	];
	if (thin.length) lines.push(`Thin bands (under 100 chars/page — scans or garbled extraction): ${thin.map((b) => `p${b.from}-${b.to}`).join(", ")}`);
	lines.push(
		notable.pages.length
			? `Notable pages (math- or picture-heavy, or thin text; ${notable.more ? `first ${notable.pages.length} of ${notable.pages.length + notable.more}` : `all ${notable.pages.length}`}): ${notable.pages.map((p) => p.page).join(", ")}`
			: "Notable pages: none flagged.",
	);
	lines.push("Read a region with pdf_extract pages='<spec>', or pdf_search with a pages spec.");
	return lines.join("\n");
}

/** pdf_extract's body: capped text extraction with the narrow-the-spec notice. */
async function pdfExtractText(pdfPath: string, pages: string, signal?: AbortSignal): Promise<string> {
	const text = await pdfExtract(pdfPath, pages, { signal });
	if (text.length > EXTRACT_CAP) {
		return `${text.slice(0, EXTRACT_CAP)}\n\n[Output truncated at ${EXTRACT_CAP} chars — narrow the page spec and extract in smaller batches.]`;
	}
	return text;
}

function toolText(toolCallId: string, toolName: string, value: string): ToolResultMessage {
	return {
		role: "toolResult",
		toolCallId,
		toolName,
		content: [{ type: "text", text: value }],
		isError: value.startsWith("ERROR:"),
		timestamp: Date.now(),
	};
}

/** Doctrine gate (the visual-maker's unlooked-finish rule, ported): never
 *  deliver a brief that consulted nothing — an unread PDF brief is made-up
 *  content, exactly the class of failure the gate exists for. */
const UNREAD_FINISH_MESSAGE =
	"You finished without consulting any page of the PDF — your brief would be invention, not reading. Extract or render the relevant pages first, then write the brief from what you actually saw.";

export async function runPdfReaderAgent(
	input: PdfReaderInput,
	opts: PdfReaderOptions = {},
): Promise<PdfResult> {
	const maxIterations = opts.maxIterations;
	let pdfPath = input.path;
	let openError: string | null;
	// Source denial is an ordinary upfront PDF failure, before parsing,
	// rendering or any model request (including direct reader invocations).
	try {
		pdfPath = resolveSourcePath(input.path);
		openError = await probeReadable(pdfPath);
	} catch (err) {
		openError = err instanceof Error ? err.message : String(err);
	}
	if (openError) {
		return { path: pdfPath, question: input.question, brief: `PDF failed: ${openError}`, pagesRead: [], pagesConsulted: [] };
	}
	const headless = opts.headless ?? getHeadless();
	// No Chrome gate (Wave E, 2026-10-10): pdf_render is native now
	// (pdfjs paints into @napi-rs/canvas in-process) — the whole pdf-reader
	// runs browser-free; text tools always worked without one.

	const tools = createPdfTools(pdfPath);
	const toolDeclarations = Object.values(tools);
	const engine = opts.engine ?? piEngineFor("pdfReader");
	// BYOK (owner, 2026-09-22): the level rides the injected engine — no
	// factory pin to consult (engine.level is the resolved/clamped value).
	const reasoning = engine.level;
	const sessionId = randomUUID();
	const capture = createBackgroundCapture({ role: "pdfReader", runId: sessionId, sourceId: opts.chatId });
	const requests = createWorkerRequestScope(engine.streamFn, opts.abortSignal);
	const streamEngine = { ...engine, streamFn: backgroundCaptureStream(requests.streamFn, capture) };
	const prompt = [
		`PDF path: ${pdfPath}`,
		`Question (what the teacher needs from this document): ${input.question || "(no question — give a structural overview)"}`,
		"",
		"Read the document per your doctrine, then produce your final brief in the required format.",
	].join("\n");

	let messages: Message[] = [{ role: "user", content: prompt, timestamp: Date.now() }];
	/** Every page the reader extracted or rendered (the citation set). */
	const consulted = new Set<number>();
	/** Pages genuinely READ — extract or render output entered the loop.
	 *  Search-hit context lines consult but don't read (the "78 pages
	 *  consulted" overstatement split, sources v1 2026-09-19). */
	const read = new Set<number>();
	let finalText = "";
	let nudged = false;
	let captureError: unknown;

	// The task owns tool execution and the citation ledger. Both frontends
	// use these same operations; only the image carrier is transport-specific.
	type RenderedPage = { page: number; image: ProcessImageResult };
	type ToolOutcome = { kind: "text"; text: string } | { kind: "render"; dpi: number; images: RenderedPage[] };
	const pageBlocks = (pages: RenderedPage[]) => pages.flatMap(({ page, image }) => image.ok
		? [
			{ type: "text" as const, text: [`Page ${page}`, ...image.hints].join("\n") },
			{ type: "image" as const, data: image.data, mimeType: image.mimeType },
		]
		: [{ type: "text" as const, text: `Page ${page}: ${image.message}` }]);
	const executeTool = async (name: string, args: Record<string, unknown>): Promise<ToolOutcome> => {
		switch (name) {
			case "pdf_info": {
				const spec = typeof args.pages === "string" && args.pages.trim() ? args.pages.trim() : undefined;
				opts.onActivity?.(spec ? `pdf_info: ${spec}` : "pdf_info: triaging");
				return { kind: "text", text: await pdfInfoText(pdfPath, spec, opts.abortSignal) };
			}
			case "pdf_extract": {
				const spec = String(args.pages ?? "all");
				opts.onActivity?.(`pdf_extract: ${spec}`);
				const text = await pdfExtractText(pdfPath, spec, opts.abortSignal);
				for (const page of specNumbers(spec, Infinity)) {
					consulted.add(page);
					read.add(page);
				}
				return { kind: "text", text };
			}
			case "pdf_search": {
				const query = String(args.query ?? "");
				const contextLines = numOr(args.context_lines, 3);
				const literal = Boolean(args.literal);
				const spec = typeof args.pages === "string" && args.pages.trim() ? args.pages.trim() : undefined;
				opts.onActivity?.(`pdf_search: "${query}"`);
				// Search-hit context lines count as consultation, not reading.
				const { hits, truncated } = await pdfSearch(pdfPath, query, {
					contextLines,
					literal,
					pages: spec,
					signal: opts.abortSignal,
				});
				for (const h of hits) consulted.add(h.page);
				const cap = hits.slice(0, 40);
				const more = hits.length - cap.length;
				const text = cap.length === 0
					? "No hits."
					: cap.map((h) => `=== Page ${h.page}, line ${h.line} ===\n${h.context}`).join("\n") +
						(more > 0 ? `\n\n[${more} more hits — narrow the query or the pages spec.]` : "");
				return {
					kind: "text",
					text: truncated
						? `${text}\n\n[Search stopped at the hit cap — more hits may exist. Narrow the pages spec or the query.]`
						: text,
				};
			}
			case "pdf_render": {
				const spec = String(args.pages ?? "1");
				const dpi = numOr(args.dpi, 150);
				const wanted = specNumbers(spec, RENDER_BATCH_CAP);
				opts.onActivity?.(`pdf_render: ${spec} @${dpi}dpi`);
				const resize = engine.model.inputLimits?.images?.resize;
				const rawFit = Math.max(resize?.maxWidth ?? 2000, resize?.maxHeight ?? 2000);
				// Bound the canvas before allocation; processImage enforces the
				// model's individual width, height and byte constraints afterward.
				const fitLongSide = Number.isFinite(rawFit) && rawFit > 0 ? Math.min(2048, rawFit) : 2000;
				const pages = await headless.renderPdfPages(pdfPath, wanted, { dpi, fitLongSide });
				if (pages.length === 0) return { kind: "text", text: "ERROR: no pages rendered (spec matched nothing?)" };
				const images: RenderedPage[] = [];
				for (const p of pages) {
					const image = await processImage(p.png, "image/png", { resizeOptions: resize });
					opts.abortSignal?.throwIfAborted();
					images.push({ page: p.page, image });
					if (image.ok) {
						consulted.add(p.page);
						read.add(p.page);
					}
				}
				return { kind: "render", dpi, images };
			}
			default: return { kind: "text", text: `ERROR: unknown tool "${name}"` };
		}
	};

	try {
		if (engine.model.provider === ANTIGRAVITY_PROVIDER) {
			opts.abortSignal?.throwIfAborted();
			const acpSessionKey = `pdf-reader:${sessionId}`;
			const labels = { pdf_info: "PDF Info", pdf_extract: "PDF Extract", pdf_search: "PDF Search", pdf_render: "PDF Render" };
			const agentTools: AgentTool<any, any>[] = Object.entries(labels).map(([name, label]) => ({
				...tools[name]!, label,
				execute: async (_id, args: Record<string, unknown>) => {
					const outcome = await executeTool(name, args ?? {});
					if (outcome.kind === "text") return { content: [{ type: "text", text: outcome.text }], details: null, isError: outcome.text.startsWith("ERROR:") };
					return {
						content: [
							{ type: "text", text: `Rendered ${outcome.images.length} page(s) at ${outcome.dpi} DPI (${outcome.images.map((pg) => `p${pg.page}`).join(", ")}). Read the images carefully (equations, diagrams, layout).` },
							...pageBlocks(outcome.images),
						],
						details: null,
					};
				},
			}));
			let turns = 0;
			const agent = createAppAgent({
				identity: APP_IDENTITY,
				sessionId,
				initialState: {
					systemPrompt: INSTRUCTIONS,
					model: engine.model,
					thinkingLevel: reasoning,
					tools: agentTools,
					messages: messages as AgentMessage[],
				},
				streamFn: streamEngine.streamFn,
				...(opts.chatId ? { onProviderStreamEvent: providerEventObserver(opts.chatId, "job:pdfReader") } : {}),
				prepareRequest: (request) => {
					opts.abortSignal?.throwIfAborted();
					capture?.begin(request.model, request.context, request.thinkingLevel);
				},
				finishTurn: () => {
					turns++;
					if (maxIterations !== undefined && turns >= maxIterations) return { action: "end" };
				},
			}, {
				chatId: acpSessionKey,
				acquireRequest: acquireNativeWorkerRequest,
				onUsage: (usage) => opts.onUsage?.(usage),
				runAcp: opts.runAcp,
			});
			const onAbort = () => agent.abort();
			opts.abortSignal?.addEventListener("abort", onAbort, { once: true });
			let errorMessage: string | undefined;
			let aborted = false;
			agent.subscribe((event: AgentEvent) => {
				if (event.type !== "message_end") return;
				const role = (event.message as { role?: string }).role;
				if (role === "assistant") {
					const m = event.message as AssistantMessage;
					capture?.reply(m);
					if (m.stopReason === "aborted") aborted = true;
					else if (m.stopReason === "error") errorMessage = m.errorMessage ?? "the model call failed";
				} else if (role === "toolResult") {
					capture?.toolResult(event.message as ToolResultMessage);
				}
			});
			try {
				await agent.continue();
				if (aborted || opts.abortSignal?.aborted) {
					const err = new Error("aborted");
					err.name = "AbortError";
					throw err;
				}
				if (errorMessage !== undefined) throw new Error(errorMessage);
				if (consulted.size === 0 && !nudged && (maxIterations === undefined || turns < maxIterations)) {
					if (!commitLiveAcpSession(acpSessionKey, agent.state.messages)) throw new Error("Antigravity PDF reader's native continuation is not synchronized");
					nudged = true;
					await agent.prompt({
						role: "user",
						content: UNREAD_FINISH_MESSAGE,
						timestamp: Date.now(),
					});
					if (aborted || opts.abortSignal?.aborted) {
						const err = new Error("aborted");
						err.name = "AbortError";
						throw err;
					}
					if (errorMessage !== undefined) throw new Error(errorMessage);
				}
				const assistants = agent.state.messages.filter((m) => (m as { role?: string }).role === "assistant") as AssistantMessage[];
				const last = assistants[assistants.length - 1];
				finalText = last
					? last.content
						.filter((c): c is { type: "text"; text: string } => c.type === "text")
						.map((c) => c.text)
						.join("")
						.trim()
					: "";
				return {
					path: pdfPath,
					question: input.question,
					brief: finalText || "(no brief text)",
					pagesRead: [...read].sort((a, b) => a - b),
					pagesConsulted: [...consulted].sort((a, b) => a - b),
				};
			} finally {
				opts.abortSignal?.removeEventListener("abort", onAbort);
				await closeLiveAcpSession(acpSessionKey);
			}
		}

		for (let iteration = 0; maxIterations === undefined || iteration < maxIterations; iteration++) {
			const result = await streamOnce(
				streamEngine,
				INSTRUCTIONS,
				messages,
				toolDeclarations,
				sessionId,
				reasoning,
				opts.abortSignal,
				opts.chatId ? providerEventObserver(opts.chatId, "job:pdfReader") : undefined,
				capture,
			);
			// Money channel: each iteration is one model call.
			opts.onUsage?.(result.usage);
			messages = [...messages, result];

			const toolCalls = result.content.filter(
				(c): c is Extract<typeof c, { type: "toolCall" }> => c.type === "toolCall",
			);
			if (toolCalls.length === 0) {
				finalText = result.content
					.filter((c): c is { type: "text"; text: string } => c.type === "text")
					.map((c) => c.text)
					.join("")
					.trim();
				// The gate stays on CONSULTED, not read: search-hit context
				// lines are genuine consultation (anti-fabrication duty) — a
				// search-only brief is honest. pagesRead is the UI's honest
				// count, not a delivery gate.
				if (consulted.size === 0 && !nudged) {
					nudged = true;
					messages = [
						...messages,
						{ role: "user", content: UNREAD_FINISH_MESSAGE, timestamp: Date.now() },
					];
					continue;
				}
				return { path: pdfPath, question: input.question, brief: finalText || "(no brief text)", pagesRead: [...read].sort((a, b) => a - b), pagesConsulted: [...consulted].sort((a, b) => a - b) };
			}

			const toolResults: ToolResultMessage[] = [];
			/** Rendered pages this batch, appended as images AFTER the tool
			 *  results — the visual-maker's image-in-the-loop idiom. */
			let renderedImages: RenderedPage[] | null = null;

			for (const call of toolCalls) {
				try {
					const outcome = await executeTool(call.name, (call.arguments ?? {}) as Record<string, unknown>);
					if (outcome.kind === "text") toolResults.push(toolText(call.id, call.name, outcome.text));
					else {
						renderedImages = [...(renderedImages ?? []), ...outcome.images];
						toolResults.push(toolText(call.id, call.name,
							`Rendered ${outcome.images.length} page(s) at ${outcome.dpi} DPI — processed images or explicit omission notes follow below. Read the images carefully (equations, diagrams, layout).`));
					}
				} catch (err) {
					// A cancelled read ends the run the way a cancelled model call
					// does; it must never reach the model as an ERROR tool result
					// it would try to work around.
					if (isAbortError(err) || opts.abortSignal?.aborted) throw err;
					const msg = err instanceof Error ? err.message : String(err);
					toolResults.push(toolText(call.id, call.name, `ERROR: ${msg}`));
				}
			}

			for (const result of toolResults) capture?.toolResult(result);
			messages = [...messages, ...toolResults];
			if (renderedImages) {
				messages = [
					...messages,
					{
						role: "user",
						content: [
							{
								type: "text",
								text: `The rendered page(s), in order (${renderedImages.map((p) => `p${p.page}`).join(", ")}):`,
							},
							...pageBlocks(renderedImages),
						],
						timestamp: Date.now(),
					},
				];
			}
		}
	} catch (err) {
		captureError = err;
		const msg = err instanceof Error ? err.message : String(err);
		return { path: pdfPath, question: input.question, brief: `PDF failed: the reader crashed — ${msg}`, pagesRead: [...read].sort((a, b) => a - b), pagesConsulted: [...consulted].sort((a, b) => a - b) };
	} finally {
		requests.close();
		capture?.finish(captureError);
	}

	// Iteration limit: deliver whatever was honestly consulted (never invention).
	return {
		path: pdfPath,
		question: input.question,
		brief: finalText || `PDF failed: iteration limit (${maxIterations}) reached without a brief.`,
		pagesRead: [...read].sort((a, b) => a - b),
		pagesConsulted: [...consulted].sort((a, b) => a - b),
	};
}

// ─── small helpers ───────────────────────────────────────────────────────────

/** Parse a page spec into concrete page numbers, capped. */
function specNumbers(spec: string, cap: number): number[] {
	// total = Infinity: bounds come from the document at execution time; the
	// cap alone protects the batch.
	const parts = spec.trim().toLowerCase() === "all" ? [`${cap}`] : spec.split(",");
	const out = new Set<number>();
	for (const part of parts) {
		const p = part.trim();
		if (!p) continue;
		if (p.includes("-")) {
			const [s, e] = p.split("-", 2) as [string, string];
			const start = Math.max(1, parseInt(s, 10) || 1);
			const end = Math.min(parseInt(e, 10) || start, start + cap - 1);
			for (let pg = start; pg <= end && out.size < cap; pg++) out.add(pg);
		} else {
			const pg = parseInt(p, 10);
			if (Number.isFinite(pg) && pg >= 1 && out.size < cap) out.add(pg);
		}
	}
	return [...out].sort((a, b) => a - b);
}

function numOr(v: unknown, dflt: number): number {
	return typeof v === "number" && Number.isFinite(v) ? v : dflt;
}

function isAbortError(err: unknown): boolean {
	return err instanceof Error && err.name === "AbortError";
}

/** Cheap upfront readability probe — real parsing happens inside the tools. */
async function probeReadable(pdfPath: string): Promise<string | null> {
	try {
		const fs = await import("node:fs/promises");
		const stat = await fs.stat(pdfPath);
		if (!stat.isFile()) return "not a regular file";
		if (stat.size === 0) return "file is empty";
		// parse probe: pdfProbe throws pdfjs's precise error for garbage files
		await pdfProbe(pdfPath);
		return null;
	} catch (err) {
		return err instanceof Error ? err.message : String(err);
	}
}

/** One raw model call (no agent loop): the visual-maker's streamOnce,
 *  duplicated here because its module keeps it private. */
async function streamOnce(
	engine: PiEngine,
	systemPrompt: string,
	messages: Message[],
	tools: Tool[],
	sessionId: string,
	reasoning: ThinkingLevel | undefined,
	abortSignal?: AbortSignal,
	onProviderStreamEvent?: ProviderEventObserver,
	capture?: BackgroundCapture,
): Promise<AssistantMessage> {
	// 0.87.1: provider-facing contexts are TranscriptContexts — the prompt
	// and tool declarations fold into a leading system message.
	// normalizeContext is the library's only Context→TranscriptContext entry.
	const stream = engine.streamFn(engine.model, normalizeContext({ systemPrompt, messages, tools }), {
		sessionId,
		reasoning: reasoning && reasoning !== "off" ? reasoning : undefined,
		signal: abortSignal,
		onProviderStreamEvent: onProviderStreamEvent as never,
	} as never);
	for await (const event of stream) {
		if (event.type === "done") { capture?.reply(event.message); return event.message; }
		if (event.type === "error") {
			capture?.reply(event.error);
			if (event.reason === "aborted") {
				const err = new Error("aborted");
				const abortedErr = err as Error & { name: string };
				abortedErr.name = "AbortError";
				throw abortedErr;
			}
			throw new Error(event.error.errorMessage ?? "the model call failed");
		}
	}
	throw new Error("the model stream ended without a result");
}