/**
 * The instruction role on the wire (#227). A reasoning model must not inherit
 * OpenAI's message role: 0.3.8 pinned pi-ai 1.0.2, whose compatibility
 * detection resolved `supportsDeveloperRole` to true for every host it did
 * not list as non-standard, so the system prompt went out as `developer`.
 * Groq renders its Qwen models with a minijinja chat template that only
 * accepts system/user/assistant/tool, and answers that request with
 *
 *   failed to template request: failed to render text output:
 *   minijinja: rendering failed: raise_exception: Unexpected message role.
 *
 * Every model call then fails — the notes import was only where the reporter
 * noticed it.
 *
 * Pi 1.10.0 resolves the role per request from the model object: `developer`
 * only when the route is api.openai.com, `system` everywhere else. These
 * cases pin that contract on the two route shapes the app owns — a built-in
 * catalog model and the custom endpoint it builds itself — so a downgrade, a
 * catalog bump or a pi.dev row cannot silently bring the 400 back.
 *
 * No behavior is exercised beyond the request body: no ambient auth, no
 * network (fetch is closed, and every case stops at payload capture).
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import { normalizeContext, type AssistantMessageEventStream, type SimpleStreamOptions } from "@earendil-works/pi-ai";

// Isolation before any module reads the environment (see tests/cache-retention.test.ts).
const directory = fs.mkdtempSync(path.join(os.tmpdir(), "lh-instruction-role-"));
const originalEnv = process.env, originalFetch = globalThis.fetch;
process.env = {
	PATH: originalEnv.PATH, HOME: directory, NODE_ENV: "test", NODE_TEST_CONTEXT: originalEnv.NODE_TEST_CONTEXT,
	LH_DATA_DIR: directory, LH_AUTH_FILE: path.join(directory, "auth.json"), GROQ_API_KEY: "fixture",
};
fs.writeFileSync(process.env.LH_AUTH_FILE!, "{}\n");
globalThis.fetch = async () => { throw new Error("CLOSED: unexpected network request"); };
const { piEngineForSpec, piModels } = await import("../src/agent/models.ts");
const { buildOpenAiCompatibleProvider } = await import("../src/server/custom-provider.ts");
const { CUSTOM_PROVIDER } = await import("../src/core/auth-keys.ts");
const { runSubagent } = await import("../src/agent/subagents/pi-run.ts");
after(() => { process.env = originalEnv; globalThis.fetch = originalFetch; fs.rmSync(directory, { recursive: true, force: true }); });

const context = normalizeContext({ systemPrompt: "Stable instructions", messages: [{ role: "user", content: "offline", timestamp: 1 }] });
const CLOSED = "CLOSED: captured payload";
/** The roles every OpenAI-compatible chat template renders; anything else is
 *  what Groq's Qwen template raises on. */
const ROLES = new Set(["system", "user", "assistant", "tool"]);
interface WirePayload { messages: { role: string; content?: unknown }[] }

async function capturedPayload(run: (options: SimpleStreamOptions) => AssistantMessageEventStream): Promise<WirePayload> {
	let captured: unknown;
	const result = await run({
		reasoning: "high",
		onPayload: (value: unknown) => { captured = value; throw new Error(CLOSED); },
	}).result();
	assert.ok(captured, result.errorMessage);
	return captured as WirePayload;
}

function assertSystemInstruction(payload: WirePayload, label: string): void {
	const instruction = payload.messages[0];
	assert.ok(instruction, `${label}: the request carries at least one message`);
	assert.equal(instruction.role, "system", `${label}: the instruction goes out as system, never as OpenAI's developer role`);
	for (const [index, message] of payload.messages.entries()) {
		assert.ok(ROLES.has(message.role), `${label}: message ${index} carries a role chat templates render (got ${message.role})`);
	}
}

test("a Groq reasoning model is instructed as system, not developer", async () => {
	// Chosen at runtime: a catalog bump may rename IDs, but every reasoning
	// chat model off OpenAI's own API shares the failure mode this pins.
	const model = piModels().getModels("groq")
		.find((candidate) => candidate.reasoning && candidate.api === "openai-completions" && !candidate.baseUrl.includes("api.openai.com"));
	assert.ok(model, "the bundled catalog ships a reasoning Groq chat model");
	const engine = piEngineForSpec({ provider: model.provider, id: model.id });
	assert.equal(engine.model.reasoning, true, "the case is only meaningful for a reasoning model");
	assertSystemInstruction(
		await capturedPayload((options) => engine.streamFn(engine.model, context, options)),
		`${engine.model.provider}/${engine.model.id}`,
	);
});

test("a custom endpoint reasoning model is instructed as system, not developer", async () => {
	const models = piModels();
	models.setProvider(buildOpenAiCompatibleProvider({
		baseUrl: "http://127.0.0.1:11434/v1",
		models: [{ id: "reasoning-fixture", reasoning: true }],
	}));
	try {
		const model = models.getModel(CUSTOM_PROVIDER.id, "reasoning-fixture");
		assert.ok(model, "the custom provider publishes the model it was built with");
		assert.equal(model.reasoning, true, "the case is only meaningful for a reasoning model");
		assertSystemInstruction(
			await capturedPayload((options) => models.streamSimple(model, context, options)),
			`${CUSTOM_PROVIDER.id}/${model.id}`,
		);
	} finally { models.deleteProvider(CUSTOM_PROVIDER.id); }
});

test("the notes-import runner sends one leading system message and only renderable roles, across a tool round trip", async () => {
	// The import's extractor/auditor run through runSubagent (not the chat
	// stream), with a submit tool and a transcript that continues after a tool
	// result. Pin the wire roles of that exact path, on a Qwen route when the
	// catalog ships one (the template family #227 names).
	const candidates = piModels().getModels("groq").filter((m) => m.reasoning && m.api === "openai-completions");
	const model = candidates.find((m) => /qwen/i.test(m.id)) ?? candidates[0];
	assert.ok(model, "the bundled catalog ships a reasoning Groq chat model");
	const base = piEngineForSpec({ provider: model.provider, id: model.id });
	const payloads: WirePayload[] = [];
	const engine = {
		...base,
		streamFn: (m: typeof base.model, c: typeof context, o?: SimpleStreamOptions) =>
			base.streamFn(m, c, { ...o, onPayload: (value: unknown) => { payloads.push(value as WirePayload); throw new Error(CLOSED); } }),
	};
	const call = { type: "toolCall" as const, id: "call_1", name: "submit", arguments: {} };
	await runSubagent([], {
		engine, systemPrompt: "Stable instructions",
		messages: [
			{ role: "user", content: "Καλημέρα — notes", timestamp: 1 },
			{ role: "assistant", content: [call], api: model.api, provider: model.provider, model: model.id, usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } }, stopReason: "toolUse", timestamp: 2 },
			{ role: "toolResult", toolCallId: "call_1", toolName: "submit", content: [{ type: "text", text: "retry" }], isError: true, timestamp: 3 },
		],
	}).catch(() => undefined);
	assert.ok(payloads[0], "the runner reached the wire");
	const roles = payloads[0].messages.map((message) => message.role);
	assert.deepEqual(roles, ["system", "user", "assistant", "tool"], `${model.provider}/${model.id}: wire roles`);
});
