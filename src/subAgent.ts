/**
 * Key under which the sub-agent label travels in a LangChain ``RunnableConfig.metadata``.
 * LangChain forwards it to callbacks (the ``metadata`` argument) and never to the model provider.
 */
export const SUB_AGENT_METADATA_KEY = "trellar_sub_agent";

const MAX_NAME_LENGTH = 64;
const NAME_PATTERN = /^[A-Za-z0-9_.-]+$/;

/**
 * Return a LangChain config that labels an LLM call with a stable sub-agent name.
 *
 * The name identifies *which* sub-agent makes the call, independently of its system prompt
 * (which may be dynamic). Pass it as the call's config:
 *
 * ```ts
 * await llm.invoke(messages, subAgent("planner"));
 * ```
 *
 * or bind it once:
 *
 * ```ts
 * const plannerLlm = llm.withConfig(subAgent("planner"));
 * ```
 *
 * Names must be static and descriptive (1-64 chars of ``A-Za-z0-9_.-``); do not build them
 * from per-request data such as user ids.
 *
 * @throws TypeError if ``name`` is not a string.
 * @throws Error if ``name`` is empty, too long, or has characters outside ``A-Za-z0-9_.-``.
 */
export function subAgent(name: string): { metadata: Record<string, string> } {
  if (typeof name !== "string") {
    throw new TypeError(`subAgent name must be a string, got ${name === null ? "null" : typeof name}`);
  }
  if (name.length === 0 || name.length > MAX_NAME_LENGTH || !NAME_PATTERN.test(name)) {
    throw new Error(
      `Invalid subAgent name ${JSON.stringify(name)}: use 1-${MAX_NAME_LENGTH} characters from ` +
        "A-Z, a-z, 0-9, '_', '.' or '-' (a stable name such as 'planner').",
    );
  }
  return { metadata: { [SUB_AGENT_METADATA_KEY]: name } };
}

/** Return the sub-agent label from callback ``metadata``, or ``null`` if absent/invalid. */
export function readSubAgent(metadata?: Record<string, unknown> | null): string | null {
  if (metadata === null || metadata === undefined || typeof metadata !== "object") return null;
  const value = metadata[SUB_AGENT_METADATA_KEY];
  return typeof value === "string" && value.length > 0 ? value : null;
}
