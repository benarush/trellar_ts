/** ``subAgent`` label on LLM start events; mirror of tests/test_sub_agent.py. */
import { HumanMessage } from "@langchain/core/messages";
import { Annotation, END, START, StateGraph } from "@langchain/langgraph";
import { describe, expect, it } from "vitest";

import { LangchainAgentCallback } from "../src/callbacks/langchain/langchainCallback.js";
import { LangchainSingleCallCallback } from "../src/callbacks/langchain/singleLangchainCallback.js";
import * as trellar from "../src/index.js";
import { readSubAgent, SUB_AGENT_METADATA_KEY } from "../src/subAgent.js";
import { ScriptedChatModel } from "./fakeChatModel.js";
import { uuid } from "./factories.js";
import { assertValidAgentLoopRequest, useCleanEnv } from "./helpers.js";

useCleanEnv();

describe("subAgent helper", () => {
  it("returns the metadata config", () => {
    expect(trellar.subAgent("planner")).toEqual({ metadata: { [SUB_AGENT_METADATA_KEY]: "planner" } });
  });

  it.each(["a", "research-agent", "support_bot.v2", "A".repeat(64)])("accepts %s", (name) => {
    expect(trellar.subAgent(name).metadata[SUB_AGENT_METADATA_KEY]).toBe(name);
  });

  it.each(["", "has space", "bad/char", "A".repeat(65), "emoji-\u2603"])("rejects %j", (name) => {
    expect(() => trellar.subAgent(name)).toThrow(/Invalid subAgent name/);
  });

  it.each([null, undefined, 5, {}])("rejects non-string %j", (name) => {
    expect(() => trellar.subAgent(name as unknown as string)).toThrow(TypeError);
  });
});

describe("readSubAgent", () => {
  it("reads the label", () => {
    expect(readSubAgent({ [SUB_AGENT_METADATA_KEY]: "planner" })).toBe("planner");
  });

  it.each([null, undefined, {}, { other: 1 }, { [SUB_AGENT_METADATA_KEY]: "" }, { [SUB_AGENT_METADATA_KEY]: 3 }, "nope"])(
    "absent or invalid is null: %j",
    (metadata) => {
      expect(readSubAgent(metadata as any)).toBeNull();
    },
  );
});

/** A handler with a started root chain. */
function setup(): LangchainAgentCallback {
  const h = new LangchainAgentCallback({ agentName: "test-agent" });
  h.handleChainStart({ name: "graph" }, { messages: [] }, uuid(), undefined, [], {}, undefined, "graph");
  return h;
}

const last = (h: LangchainAgentCallback) => h.events[h.events.length - 1]!;
const serialized = { kwargs: { model: "m" } };

describe("callback stamps the label", () => {
  it("chat model start with label", () => {
    const h = setup();
    h.handleChatModelStart(serialized, [[new HumanMessage("hi")]], uuid(), undefined, {}, [], trellar.subAgent("planner").metadata);
    expect(last(h)["sub_agent_name"]).toBe("planner");
  });

  it("chat model start without label", () => {
    const h = setup();
    h.handleChatModelStart(serialized, [[new HumanMessage("hi")]], uuid(), undefined, {}, [], { langgraph_node: "planner_node" });
    expect(last(h)["sub_agent_name"]).toBeNull();
  });

  it("chat model start without metadata argument", () => {
    const h = setup();
    h.handleChatModelStart(serialized, [[new HumanMessage("hi")]], uuid(), undefined, {});
    expect(last(h)["sub_agent_name"]).toBeNull();
  });

  it("llm start with label", () => {
    const h = setup();
    h.handleLLMStart(serialized, ["hi"], uuid(), undefined, {}, [], trellar.subAgent("writer").metadata);
    expect(last(h)["sub_agent_name"]).toBe("writer");
  });

  it("single-call callback forwards the label", () => {
    const h = new LangchainSingleCallCallback({ agentName: "single" });
    h.handleChatModelStart(serialized, [[new HumanMessage("hi")]], uuid(), undefined, {}, [], trellar.subAgent("classifier").metadata);
    expect(last(h)["sub_agent_name"]).toBe("classifier");
  });

  it("events match the backend schema", () => {
    const h = setup();
    h.handleChatModelStart(serialized, [[new HumanMessage("hi")]], uuid(), undefined, {}, [], trellar.subAgent("planner").metadata);
    h.handleLLMStart(serialized, ["hi"], uuid(), undefined, {});
    assertValidAgentLoopRequest({
      context: h.events,
      trace_id: h.traceId,
      agent_name: h.agentName,
      observability_call: false,
      single_call: false,
      available_tools: [],
    });
  });
});

describe("LangGraph propagation", () => {
  const State = Annotation.Root({ text: Annotation<string>() });

  /** Run a one-node graph with the Trellar agent as a graph-level callback. */
  async function run(node: (config: any) => Promise<void>): Promise<LangchainAgentCallback> {
    const handler = new LangchainAgentCallback({ agentName: "graph-agent" });
    const graph = new StateGraph(State)
      .addNode("node", async (state, config) => {
        await node(config);
        return state;
      })
      .addEdge(START, "node")
      .addEdge("node", END)
      .compile();
    await graph.invoke({ text: "hi" }, { callbacks: [handler] });
    return handler;
  }

  const llmStarts = (h: LangchainAgentCallback) => h.events.filter((e) => e["event"] === "on_chat_model_start");

  it("per-call config label arrives while the graph callbacks are still inherited", async () => {
    const llm = new ScriptedChatModel([{ content: "ok" }]);
    const handler = await run(async () => {
      await llm.invoke("hello", trellar.subAgent("planner"));
    });
    expect(llmStarts(handler).map((e) => e["sub_agent_name"])).toEqual(["planner"]);
  });

  it("withConfig binding works and unlabeled calls are null", async () => {
    const planner = new ScriptedChatModel([{ content: "a" }]).withConfig(trellar.subAgent("planner"));
    const writer = new ScriptedChatModel([{ content: "b" }]).withConfig(trellar.subAgent("writer"));
    const unlabeled = new ScriptedChatModel([{ content: "c" }]);
    const handler = await run(async () => {
      await planner.invoke("one");
      await writer.invoke("two");
      await unlabeled.invoke("three");
    });
    expect(llmStarts(handler).map((e) => e["sub_agent_name"])).toEqual(["planner", "writer", null]);
  });
});
