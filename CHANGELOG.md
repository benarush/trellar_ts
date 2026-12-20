# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.9.1] - 2026-12-20

### Added
- `subAgent(name)`: label an LLM call with a stable sub-agent name, e.g.
  `await llm.invoke(messages, subAgent("planner"))` or `llm.withConfig(subAgent("planner"))`.
  The name travels in the LangChain config metadata (never sent to the provider) and is
  recorded as `sub_agent_name` on `on_chat_model_start` / `on_llm_start` events (`null`
  when unlabeled). Strands records `agent.name` as `sub_agent_name` on
  `on_chat_model_start`. The field is additive and optional; the backend can use it for
  exact-name lookup instead of SimHash. Same behavior as `trellar.sub_agent` in the Python
  library 0.9.1.

## [0.9.0] - 2026-12-06

### Changed (breaking)
- `AgentLoopResult.score` (1-10) is removed. `AgentLoopResult` is now a class with `status`
  (`"clear"`, `"critical"` or `"pending"`) and `findings`, a list of the new `Finding`
  (`domain`, `nodeName`, `vectors`, `explanation`). Convenience properties: `isCritical`,
  `isPending`, `foundSecurityIssue`, `foundPlanningIssue` and `hasFinding(domain)`.
  `explanation` is now a short run summary, and `shouldStopNetwork` is unchanged
  (critical does not mean stop).
- `NetworkHaltedError` carries `status` and `findings` instead of `score`.
- Needs a backend that answers with `status` (older backends send `score`).

## [0.8.2] - 2026-11-09

### Added
- LangChain and Strands: `on_chat_model_start` / `on_llm_start` events now carry
  `thinking_config`, the model's reasoning/thinking settings exactly as configured
  (e.g. `{ thinking: { type: "enabled", budget_tokens: 2000 } }`,
  `{ reasoning_effort: "high" }`, `{ thinkingConfig: { thinkingBudget: 1024 } }`), or `null`
  when none are set. Only an allowlist of reasoning keys is read from the model config, so
  API keys and other settings are never sent. Same design as the Python library: a
  dispatcher plus one module per provider in `src/callbacks/utils/reasoningExtraction`.

## [0.8.1] - 2026-11-01

### Added
- Tags: `trellarLangchainAgent`, `trellarLangchainSingleCall`, `trellarStrandsAgent`
  and `trellarStrandsSingleCall` accept `tags` as a third argument, and `evaluateConfidence()`
  accepts `{ tags }` (merged on top; the per-call value wins). The merged flat object
  is sent as a top-level `tags` field in the payload.

## [0.8.0] - 2026-10-23

### Added
- `input_tokens` and `output_tokens` on `on_llm_end` events for both LangChain and Strands
  (`null` when the provider reports no usage). The existing `token_usage` field is
  unchanged.
- `duration_seconds` on model and tool end/error events (`on_llm_end`, `on_llm_error`,
  `on_tool_end`, `on_tool_error`) for both LangChain and Strands: how long the call took,
  in seconds.
- `total_duration_seconds` at the top level of the `agent-loop` request payload (not inside
  the events), for both LangChain and Strands: wall time in seconds from the root run's
  start to the moment the payload is built (the whole run when auto-evaluated at the end,
  elapsed-so-far for a manual mid-run call, the call duration for a single LLM call).
  `null` when no run has started.

## [0.7.1] - 2026-10-18

### Fixed
- Strands: every Trellar hook handler is now wrapped in a `guardedHook` helper, so an
  error inside telemetry is logged and swallowed instead of throwing into the host
  application.

## [0.7.0] - 2026-10-10

### Added
- Strands: registering the Trellar agent on the Graph/Swarm now binds every node's
  Agent automatically, so `plugins: [trellarAgent]` on each Agent is no longer needed
  (still harmless, and still required for a standalone Agent). Registration is
  idempotent: nothing is recorded twice.

### Changed
- `trellarStrandsSingleCall` and `trellarLangchainSingleCall` now default to `ObservabilityMode.ALWAYS` (was `NONE`): a single call cannot be evaluated manually, so with no mode it used to evaluate nothing. Pass `ObservabilityMode.NONE` to keep the old behavior.
- The public factory functions are renamed to product-friendly names (matching
  the Python package):
  `getAgentGuard` -> `trellarLangchainAgent`,
  `getSingleCallGuard` -> `trellarLangchainSingleCall`,
  `getStrandsGuard` -> `trellarStrandsAgent`,
  `getStrandsSingleCallGuard` -> `trellarStrandsSingleCall`.
  `runWithGuard` is now `runWithTrellarAgent` and the `GuardState` type is now
  `TrellarAgentState`. Behavior and the payload sent to the back-end are unchanged.
- Callback classes renamed accordingly (`AgentGuardCallback` ->
  `LangchainAgentCallback`, `SingleCallGuardCallback` ->
  `LangchainSingleCallCallback`, `StrandsGuardCallback` ->
  `StrandsAgentCallback`, `StrandsSingleCallGuardCallback` ->
  `StrandsSingleCallCallback`).

### Deprecated
- `getAgentGuard`, `getSingleCallGuard`, `getStrandsGuard`,
  `getStrandsSingleCallGuard` and `runWithGuard` still work but emit a Node
  `DeprecationWarning` and will be removed in a future release.

## [0.6.1] - 2026-10-06

First TypeScript release. A one-to-one port of the Python `trellar` 0.6.1: same
callbacks, same events and text formats, and the same payload sent to
`/agent-gateway/v1/agent-loop`.

### Added
- `evaluateConfidence()`, `ObservabilityMode`, `AgentLoopResult`,
  `NetworkHaltedError`, `TrellarHTTPError`.
- LangChain / LangGraph support (`trellar/langchain`): `getAgentGuard`,
  `getSingleCallGuard`.
- Strands Agents support (`trellar/strands`): `getStrandsGuard`,
  `getStrandsSingleCallGuard`.
- `AsyncLocalStorage`-based guard resolution (the equivalent of Python's
  `ContextVar`) so concurrent runs in one process stay isolated, plus the
  `runWithGuard()` escape hatch.
- ESM + CommonJS builds with type declarations; Node.js 20, 22, 24 and 26
  (Strands: Node.js 22+).

[Unreleased]: https://github.com/benarush/trellar_ts/compare/v0.8.2...HEAD
[0.8.2]: https://github.com/benarush/trellar_ts/releases/tag/v0.8.2
[0.8.1]: https://github.com/benarush/trellar_ts/releases/tag/v0.8.1
[0.8.0]: https://github.com/benarush/trellar_ts/releases/tag/v0.8.0
[0.7.1]: https://github.com/benarush/trellar_ts/releases/tag/v0.7.1
[0.7.0]: https://github.com/benarush/trellar_ts/releases/tag/v0.7.0
[0.6.1]: https://github.com/benarush/trellar_ts/releases/tag/v0.6.1
