// Opt-in aggregate diagnostics for ChatGPT requests. Never log provider error
// text, message content, image data, identifiers, or credentials: the desktop
// shell mirrors console output into userData/logs/main.log.
export function chatGPTDiagnosticEnabled(): boolean {
	return process.env.LH_CHATGPT_DIAGNOSTICS === "1";
}

export function chatGPTDiagnostic(event: string, fields: Record<string, string | number | boolean | null>): void {
	if (!chatGPTDiagnosticEnabled()) return;
	try { console.error(`[chatgpt-diag] ${event} ${JSON.stringify(fields)}`); } catch { /* Observation must not fail a request. */ }
}
