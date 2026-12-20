import type { Api, AssistantMessage, Message, Model, SimpleStreamOptions, StreamFunction, TranscriptContext } from "@earendil-works/pi-ai";
import { streamSimple } from "@earendil-works/pi-ai/api/openai-responses";
import { AssistantMessageEventStream } from "@earendil-works/pi-ai/utils/event-stream";
import { transformMessages } from "@earendil-works/pi-ai/api/transform-messages";
import { chatGPTAbortController, chatGPTScope, chatGPTScopeCurrent, chatGPTLease, chatGPTDenial } from "./chatgpt-bridge.ts";
import type { AdmissionScope, ChatGPTDispatchLifecycle } from "./chatgpt-request-cycle.ts";
import { capturePreparedBackgroundPayload } from "./background-capture.ts";
import { chatGPTDiagnostic } from "./chatgpt-diagnostics.ts";

const USAGE = "https://chatgpt.com/settings/usage";
export const CHATGPT_IMAGE_BYTE_BUDGET = 30 * 1024 * 1024;
const OMITTED_IMAGE_NOTE = "[Image omitted to stay within request size limit.]";

/** Failure classes mirror the messages below one-to-one, so an opt-in
 *  diagnostic can name a cause without carrying provider text. */
export type ChatGPTFailureKind = "size_limit" | "usage_limit" | "permission" | "session_expired" | "background" | "not_eligible" | "cancelled" | "catalog" | "incomplete" | "unknown";

const CHATGPT_FAILURES: readonly { kind: ChatGPTFailureKind; match: RegExp; message: string }[] = [
	{ kind: "size_limit", match: /\b413\b|payload too large|request too large|entity too large|body too large|request_too_large/i, message: "ChatGPT request exceeded the size limit (HTTP 413). Start a new session or use smaller images. No API-key fallback was used." },
	{ kind: "usage_limit", match: /subscription_sharing_usage_limit_exceeded|quota|429/, message: `ChatGPT plan usage limit reached. Manage usage at ${USAGE}. No API-key fallback was used.` },
	{ kind: "permission", match: /scope|authorization_context|permission/, message: "ChatGPT plan permission is missing. Reconnect in Providers and authorize plan use. No API-key fallback was used." },
	{ kind: "session_expired", match: /expired|invalid_grant|401|invalid_user/, message: "Your ChatGPT session expired. Reconnect in Providers. No API-key fallback was used." },
	{ kind: "background", match: /background|Background/, message: "ChatGPT background use is off in this app. Enable Allow background use for all ChatGPT accounts in Providers to run this work. No API-key fallback was used." },
	{ kind: "not_eligible", match: /eligible|403/, message: "This ChatGPT account or workspace does not permit this request. Check ChatGPT settings; reconnecting may not change eligibility." },
	{ kind: "cancelled", match: /cancel|abort|closed|disconnect/i, message: "ChatGPT request cancelled or connection closed. No API-key fallback was used." },
	{ kind: "catalog", match: /catalog|model/, message: "The selected model is unavailable for this ChatGPT account. Refresh Providers and explicitly choose an available model. No API-key fallback was used." },
	{ kind: "incomplete", match: /incomplete|terminal|interrupted|stop reason/, message: "ChatGPT returned an incomplete response. Retry when ready; no API-key fallback was used." },
];

function chatGPTFailure(message: string) {
	return CHATGPT_FAILURES.find((failure) => failure.match.test(message));
}

export function chatGPTFailureKind(message: string): ChatGPTFailureKind {
	return chatGPTFailure(message)?.kind ?? "unknown";
}

export function chatGPTStreamError(message: string): string {
	return chatGPTFailure(message)?.message ?? "ChatGPT request failed. Check your connection and ChatGPT usage, then retry. No API-key fallback was used.";
}

/** Restrict the body at the final payload seam, even if caller samplingParams add fields. */
export function chatGPTPayload(raw: unknown, selectedModelId: string): Record<string, unknown> {
	const payload = raw as Record<string, unknown>;
	const out: Record<string, unknown> = { model: selectedModelId, store: false, stream: true };
	for (const key of ["instructions", "reasoning", "include", "text", "tool_choice", "parallel_tool_calls", "prompt_cache_key"]) {
		if (payload[key] !== undefined) out[key] = payload[key];
	}
	if (!Array.isArray(payload.input)) throw new Error("ChatGPT requires stateless input history");
	out.input = payload.input.map((item) => item?.role === "system" ? { ...item, role: "developer" } : item);
	if (Array.isArray(payload.tools) && payload.tools.length) {
		if (payload.tools.some((tool) => tool.type !== "function" && tool.type !== "custom")) throw new Error("Unsupported ChatGPT tool capability");
		out.tools = [{ type: "namespace", name: "learnharness", description: "LearnHarness local learning tools", tools: payload.tools }];
	}
	return out;
}

/** What one request's inline images weighed, and what the budget did to them.
 *  Aggregate numbers only: no image data, text or identifiers. */
export interface ChatGPTImageBudget {
	images: number;
	imageBytes: number;
	keptImages: number;
	keptImageBytes: number;
	omittedImages: number;
	omittedImageBytes: number;
	budgetBytes: number;
}

function imageBudget(budgetBytes: number): ChatGPTImageBudget {
	return { images: 0, imageBytes: 0, keptImages: 0, keptImageBytes: 0, omittedImages: 0, omittedImageBytes: 0, budgetBytes };
}

/** Bound base64 image data (not the whole request) to a contiguous newest-first suffix.
 * Once an image does not fit, omit it and all older images, without altering saved history.
 * One walk serves both the trim and its counts, so they cannot drift. */
function walkChatGPTImages(messages: Message[], maxBytes: number, budget: ChatGPTImageBudget): Message[] {
	let usedBytes = 0;
	let budgetExceeded = false;
	let anyChanged = false;
	const out = messages.slice();
	for (let i = messages.length - 1; i >= 0; i--) {
		const msg = messages[i]!;
		if ((msg.role !== "user" && msg.role !== "toolResult") || !Array.isArray(msg.content)) continue;
		let msgChanged = false;
		const nextContent = msg.content.slice();
		for (let j = msg.content.length - 1; j >= 0; j--) {
			const block = msg.content[j]!;
			if (block.type !== "image") continue;
			const bytes = Buffer.byteLength(block.data, "utf8");
			budget.images++;
			budget.imageBytes += bytes;
			if (!budgetExceeded && usedBytes + bytes <= maxBytes) {
				usedBytes += bytes;
				budget.keptImages++;
				budget.keptImageBytes += bytes;
				continue;
			}
			budgetExceeded = true;
			budget.omittedImages++;
			budget.omittedImageBytes += bytes;
			msgChanged = true;
			nextContent[j] = { type: "text", text: OMITTED_IMAGE_NOTE };
		}
		if (msgChanged) {
			anyChanged = true;
			out[i] = { ...msg, content: nextContent };
		}
	}
	return anyChanged ? out : messages;
}

export function trimChatGPTImagesToBudget(messages: Message[], maxBytes: number = CHATGPT_IMAGE_BYTE_BUDGET): Message[] {
	return walkChatGPTImages(messages, maxBytes, imageBudget(maxBytes));
}

export function chatGPTImageBudget(messages: Message[], maxBytes: number = CHATGPT_IMAGE_BYTE_BUDGET): ChatGPTImageBudget {
	const budget = imageBudget(maxBytes);
	walkChatGPTImages(messages, maxBytes, budget);
	return budget;
}

/** Only ChatGPT history is translated. Mixed API-key history keeps its actual identity.
 * Returns the budget applied to the very request that will be sent. */
export function prepareChatGPTHistory(context: TranscriptContext, logicalModel: Model<Api>): { messages: Message[]; imageBudget: ChatGPTImageBudget } {
	// Apply Pi's normal foreign-model signature treatment BEFORE the alias
	// becomes openai, or real API-key turns could look like subscription turns.
	const budget = imageBudget(CHATGPT_IMAGE_BYTE_BUDGET);
	const messages = walkChatGPTImages(transformMessages(context.messages, logicalModel), CHATGPT_IMAGE_BYTE_BUDGET, budget)
		.map((m) => m.role === "assistant" && m.provider === "chatgpt" ? { ...m, provider: "openai" } : m);
	return { messages, imageBudget: budget };
}

export function chatGPTHistory(context: TranscriptContext, logicalModel: Model<Api>): TranscriptContext {
	return { ...context, messages: prepareChatGPTHistory(context, logicalModel).messages };
}
function empty(model: Model<Api>): AssistantMessage {
	return { role: "assistant", api: model.api, provider: "chatgpt", model: model.id, content: [], stopReason: "error", timestamp: Date.now(), usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } } };
}
export function chatGPTStream(background: () => boolean, lifecycle?: ChatGPTDispatchLifecycle): StreamFunction<Api, SimpleStreamOptions> {
	return (logicalModel, context, options) => {
		const output = new AssistantMessageEventStream();
		const purpose = background();
		const { controller, release } = chatGPTAbortController(purpose);
		const signal = options?.signal ? AbortSignal.any([options.signal, controller.signal]) : controller.signal;
		void (async () => {
			let partial = empty(logicalModel);
			let completed = false;
			let failure = "";
			let scope: AdmissionScope | undefined;
			let committed = false;
			let terminal = false;
			let imageBudget: ChatGPTImageBudget | undefined;
			const check = () => { if (signal.aborted || !scope || !chatGPTScopeCurrent(scope)) throw new Error("cancelled or catalog authority changed"); };
			try {
				if (logicalModel.provider !== "chatgpt") throw new Error("ChatGPT account catalog has no selected model");
				if (Object.keys(options?.headers ?? {}).some((key) => key.toLowerCase() === "authorization")) throw new Error("Authorization override is forbidden");
				scope = chatGPTScope(logicalModel.id);
				lifecycle?.captured(scope);
				const credentials = await chatGPTLease(scope, purpose);
				check();
				// NEVER dispatch through Models under openai: that would expose ambient API-key fallback.
				const transport: Model<"openai-responses"> = { ...logicalModel, api: "openai-responses", provider: "openai", baseUrl: "https://api.openai.com/v1", headers: undefined, samplingParams: undefined, compat: { ...logicalModel.compat, supportsDeveloperRole: true } };
				const delegate = options?.fetch ?? globalThis.fetch;
				const request = prepareChatGPTHistory(context, logicalModel);
				imageBudget = request.imageBudget;
				const source = streamSimple(transport, { ...context, messages: request.messages }, {
					...options,
					apiKey: credentials.accessToken,
					signal,
					maxRetries: 0,
					headers: { "OpenAI-Beta": null, ...options?.headers },
					fetch: (input, init) => {
						check();
						if (committed) throw new Error("ChatGPT does not retry admitted requests");
						lifecycle?.beforeDispatch(scope!);
						committed = true;
						return delegate(input, init);
					},
					onPayload: async (raw, model) => {
						const replacement = await options?.onPayload?.(raw, model);
						const payload = chatGPTPayload(replacement === undefined ? raw : replacement, logicalModel.id);
						check();
						capturePreparedBackgroundPayload(payload, logicalModel);
						return payload;
					},
					onProviderStreamEvent: async (raw, model) => {
						const event = raw as { type?: string; code?: string; error?: { code?: string }; response?: { error?: { code?: string }; status?: string } };
						if (event.type === "response.completed" && event.response?.status === "completed" && !event.response?.error) completed = true;
						if (["response.incomplete", "response.failed", "error"].includes(event.type ?? "") || event.response?.error) failure = event.code || event.error?.code || event.response?.error?.code || "incomplete terminal response";
						await options?.onProviderStreamEvent?.(raw, model);
					},
				});
				for await (const event of source) {
					const message = "partial" in event ? event.partial : event.type === "done" ? event.message : event.error;
					// Copy the message, not its tool/reasoning blocks: IDs/signatures remain byte-for-byte intact.
					partial = { ...message, provider: "chatgpt" };
					if (event.type === "done") {
						if (!completed || failure) throw new Error(failure || "missing terminal response.completed");
						terminal = true;
						output.push({ ...event, message: partial });
					} else if (event.type === "error") {
						throw new Error(failure || event.error.errorMessage || "ChatGPT stream error");
					} else output.push({ ...event, partial });
				}
			} catch (err) {
				if (terminal) return;
				const failureMessage = err instanceof Error ? err.message : "";
				if (!committed) lifecycle?.noDispatch(await chatGPTDenial(scope, controller, options?.signal?.aborted === true, purpose));
				partial = { ...partial, stopReason: signal.aborted ? "aborted" : "error", errorMessage: chatGPTStreamError(failureMessage) };
				// Opt-in aggregate line: the reason class and what the image budget
				// saw and did. Provider text, message content, identifiers and
				// credentials never reach the log.
				chatGPTDiagnostic("chatgpt.request.failed", {
					reason: chatGPTFailureKind(failureMessage),
					background: purpose,
					inputImages: imageBudget?.images ?? null,
					inputImageBytes: imageBudget?.imageBytes ?? null,
					keptImages: imageBudget?.keptImages ?? null,
					omittedImages: imageBudget?.omittedImages ?? null,
					omittedImageBytes: imageBudget?.omittedImageBytes ?? null,
					imageBudgetBytes: imageBudget?.budgetBytes ?? null,
				});
				output.push({ type: "error", reason: partial.stopReason as "error" | "aborted", error: partial });
			} finally { release(); output.end(); }
		})();
		return output;
	};
}
