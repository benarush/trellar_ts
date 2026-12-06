import { type TrellarAgentState, resolveActiveTrellarAgent } from "./context.js";
import * as settings from "./settings.js";
import { checkTags, type Tags } from "./tags.js";

/**
 * One thing Trellar found wrong in the run, reported by one evaluator.
 *
 * ``domain`` ("security", "planning", ...) and ``vectors`` (e.g. "DATA_LEAK") are plain
 * strings on purpose: a newer backend can add domains or vectors without breaking this SDK.
 */
export interface Finding {
  readonly domain: string;
  /** The agent or tool it is about; ``null`` when it concerns the run as a whole. */
  readonly nodeName: string | null;
  readonly vectors: readonly string[];
  readonly explanation: string;
}

export interface AgentLoopResultInit {
  explanation: string;
  status: string;
  decisionIdentifier: string;
  shouldStopNetwork: boolean;
  findings?: readonly Finding[];
}

/** Result of one ``evaluateConfidence()`` call. Immutable. */
export class AgentLoopResult {
  /** Short summary of the run. */
  readonly explanation: string;
  /**
   * ``"clear"`` (nothing found), ``"critical"`` (a security event or a critical
   * planning-against-execution problem) or ``"pending"`` (an observability call:
   * the evaluation is queued, not ready yet).
   */
  readonly status: string;
  readonly decisionIdentifier: string;
  /**
   * A rule you configured says the run must halt (see ``NetworkHaltedError``).
   * Independent of ``status``: a run can be critical without a halt.
   */
  readonly shouldStopNetwork: boolean;
  /** The evidence behind a ``"critical"`` status; empty otherwise. */
  readonly findings: readonly Finding[];

  constructor(init: AgentLoopResultInit) {
    this.explanation = init.explanation;
    this.status = init.status;
    this.decisionIdentifier = init.decisionIdentifier;
    this.shouldStopNetwork = init.shouldStopNetwork;
    this.findings = Object.freeze([...(init.findings ?? [])]);
    Object.freeze(this);
  }

  get isCritical(): boolean {
    return this.status === "critical";
  }

  get isPending(): boolean {
    return this.status === "pending";
  }

  hasFinding(domain: string): boolean {
    return this.findings.some((finding) => finding.domain === domain);
  }

  get foundSecurityIssue(): boolean {
    return this.hasFinding("security");
  }

  get foundPlanningIssue(): boolean {
    return this.hasFinding("planning");
  }
}

interface RawFinding {
  domain: string;
  node_name?: string | null;
  vectors?: string[];
  explanation?: string;
}

/** Build ``Finding`` objects from the response; unknown keys are ignored. */
function parseFindings(rawFindings: RawFinding[] | undefined): Finding[] {
  return (rawFindings ?? []).map((raw) =>
    Object.freeze({
      domain: raw.domain,
      nodeName: raw.node_name ?? null,
      vectors: Object.freeze([...(raw.vectors ?? [])]),
      explanation: raw.explanation ?? "",
    }),
  );
}

/**
 * Controls whether the Trellar agent auto-triggers ``evaluateConfidence()`` when the
 * graph's root run finishes (i.e. ``graph.invoke()`` is about to return).
 *
 * - ``ALWAYS``           -- always auto-call at the end of the run.
 * - ``IF_NOT_EVALUATED`` -- auto-call at the end only if ``evaluateConfidence()``
 *   was not already successfully called anywhere during the run.
 * - ``NONE``             -- never auto-call (default).
 *
 * Errors raised by an auto-triggered call are caught and logged, never
 * propagated out of ``graph.invoke()``.
 */
export const ObservabilityMode = {
  ALWAYS: "always",
  IF_NOT_EVALUATED: "if_not_evaluated",
  NONE: "none",
} as const;

export type ObservabilityMode = (typeof ObservabilityMode)[keyof typeof ObservabilityMode];

/** Validate an ``ObservabilityMode`` value (Python: ``ObservabilityMode(value)``). */
export function parseObservabilityMode(value: unknown): ObservabilityMode {
  const allowed = Object.values(ObservabilityMode) as string[];
  if (typeof value === "string" && allowed.includes(value)) return value as ObservabilityMode;
  throw new Error(`${String(value)} is not a valid ObservabilityMode`);
}

/** Raised when the Trellar backend signals the agent network must stop. */
export class NetworkHaltedError extends Error {
  readonly explanation: string;
  readonly status: string;
  readonly decisionIdentifier: string;
  readonly findings: readonly Finding[];

  constructor(explanation: string, status: string, decisionIdentifier: string, findings: readonly Finding[] = []) {
    super(`Trellar halted the agent network (decision_identifier=${decisionIdentifier}): ${explanation}`);
    this.name = "NetworkHaltedError";
    this.explanation = explanation;
    this.status = status;
    this.decisionIdentifier = decisionIdentifier;
    this.findings = findings;
  }
}

/** Raised on non-2xx responses from the Trellar backend (Python: ``requests.HTTPError``). */
export class TrellarHTTPError extends Error {
  readonly status: number;
  readonly statusText: string;
  readonly body: string;
  readonly url: string;

  constructor(status: number, statusText: string, url: string, body: string) {
    super(`${status} ${statusText} for url: ${url}`);
    this.name = "TrellarHTTPError";
    this.status = status;
    this.statusText = statusText;
    this.url = url;
    this.body = body;
  }
}

export interface EvaluateConfidenceOptions {
  /** Bearer token. Defaults to the ``TRELLAR_API_KEY`` env var. */
  apiKey?: string;
  /** HTTP request timeout in seconds (default 30). */
  timeout?: number;
  /** Flat labels for this call, merged on top of the creation tags (this call wins). */
  tags?: Tags;
  /**
   * Internal -- set by the Trellar agent's auto-trigger (see ``ObservabilityMode``) to
   * mark the request as automatic rather than a manual call. Not for external use.
   */
  _observabilityCall?: boolean;
}

/**
 * Send ``trellarAgent``'s recorded run to the backend. Shared by the public
 * ``evaluateConfidence()`` and by the Trellar agents' auto-trigger, which already
 * holds the Trellar agent and must not depend on async-context lookup.
 *
 * @internal
 */
export async function evaluateWithTrellarAgent(
  trellarAgent: TrellarAgentState,
  options: EvaluateConfidenceOptions = {},
): Promise<AgentLoopResult> {
  const { apiKey, timeout = 30.0, tags, _observabilityCall = false } = options;
  const mergedTags = { ...(trellarAgent.tags ?? {}), ...checkTags(tags) };

  if (!trellarAgent.traceId) {
    throw new Error(
      "trace_id could not be resolved. Make sure trellarLangchainAgent() is passed to " +
        "graph.invoke() before calling evaluateConfidence().",
    );
  }
  const resolvedTraceId = String(trellarAgent.traceId);

  const baseUrl = settings.DEFAULT_ENDPOINT.replace(/\/+$/, "");
  const key = apiKey || settings.getEnvApiKey();
  if (!key) {
    throw new Error(
      `apiKey must be provided or set via ${settings.ENV_TRELLAR_API_KEY} environment variable.`,
    );
  }

  const url = `${baseUrl}/agent-gateway/v1/agent-loop`;
  const payload = {
    context: trellarAgent.events,
    trace_id: resolvedTraceId,
    agent_name: trellarAgent.agentName,
    observability_call: _observabilityCall,
    single_call: trellarAgent.isSingleCall ?? false,
    // Wall time from the root run's start until now: the full run when auto-evaluated
    // at the end, "so far" for a manual mid-run call.
    total_duration_seconds: trellarAgent.totalDurationSeconds?.() ?? null,
    // One entry per distinct toolset bound during this run, keyed by a
    // content hash (not the model name) so the backend can correlate it
    // back to the exact SubAgent that declared it.
    available_tools: Object.entries(trellarAgent.availableTools).map(([toolsHash, tools]) => ({
      tools_hash: toolsHash,
      tools,
    })),
    // Creation-time tags + this call's tags (this call wins on a same key).
    tags: mergedTags,
  };

  const response = await fetch(url, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${key}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(Math.round(timeout * 1000)),
  });

  if (!response.ok) {
    let body = "";
    try {
      body = await response.text();
    } catch {
      body = "";
    }
    throw new TrellarHTTPError(response.status, response.statusText, url, body);
  }

  const data = (await response.json()) as {
    explanation: string;
    status: string;
    decision_identifier: string;
    should_stop_network: boolean;
    findings?: RawFinding[];
  };
  const result = new AgentLoopResult({
    explanation: data.explanation,
    status: data.status,
    decisionIdentifier: data.decision_identifier,
    shouldStopNetwork: data.should_stop_network,
    findings: parseFindings(data.findings),
  });
  trellarAgent._evaluated = true;

  if (result.shouldStopNetwork && !_observabilityCall) {
    throw new NetworkHaltedError(result.explanation, result.status, result.decisionIdentifier, result.findings);
  }

  return result;
}

/**
 * Call the Trellar backend to evaluate the run so far.
 *
 * ``context``, ``trace_id``, and ``agent_name`` are all resolved automatically
 * from the active Trellar agent (``trellarLangchainAgent`` / ``trellarStrandsAgent`` ...) -- no
 * manual wiring needed. Must be called from inside a graph node while the run
 * is still in progress, not after ``graph.invoke()`` returns.
 *
 * @throws Error when no active Trellar agent / trace id / api key can be resolved.
 * @throws TrellarHTTPError on non-2xx responses.
 * @throws NetworkHaltedError when the backend signals that the agent network must stop.
 */
export async function evaluateConfidence(options: EvaluateConfidenceOptions = {}): Promise<AgentLoopResult> {
  const trellarAgent = resolveActiveTrellarAgent();
  if (trellarAgent === undefined) {
    throw new Error(
      "No active callback handler found. Use trellarLangchainAgent() to create one " +
        "and pass it to graph.invoke() before calling evaluateConfidence(). " +
        "If several runs execute concurrently, wrap the calling code in runWithTrellarAgent(trellarAgent, fn).",
    );
  }
  return evaluateWithTrellarAgent(trellarAgent, options);
}
