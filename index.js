import { tool } from "@langchain/core/tools";
import { z } from "zod";
import { ChatOpenAI } from "@langchain/openai";
import { config } from "dotenv";

import { MessagesAnnotation, StateGraph } from "@langchain/langgraph";
import {
  ToolMessage,
  SystemMessage,
  HumanMessage,
} from "@langchain/core/messages";

config();

const llm = new ChatOpenAI({
  apiKey: process.env.OPENAI_API_KEY,
  model: "gpt-4o",
});

const multiply = tool(
  async ({ a, b }) => {
    return `${a * b}`;
  },
  {
    name: "multiply",
    description: "multiply two numbers.",
    schema: z.object({
      a: z.number().describe("first number"),
      b: z.number().describe("second number"),
    }),
  }
);

const add = tool(
  async ({ a, b }) => {
    return `${a + b}`;
  },
  {
    name: "add",
    description: "add two numbers.",
    schema: z.object({
      a: z.number().describe("first number"),
      b: z.number().describe("second number"),
    }),
  }
);

const divide = tool(
  async ({ a, b }) => {
    return `${a / b}`;
  },
  {
    name: "divide",
    description: "divide two numbers.",
    schema: z.object({
      a: z.number().describe("first number"),
      b: z.number().describe("second number"),
    }),
  }
);

const substrate = tool(
  async ({ a, b }) => {
    return `${a - b}`;
  },
  {
    name: "substrate",
    description: "substrate two numbers.",
    schema: z.object({
      a: z.number().describe("first number"),
      b: z.number().describe("second number"),
    }),
  }
);

const tools = [add, multiply, divide];
const toolsByName = Object.fromEntries(tools.map((tool) => [tool.name, tool]));
const llmWithTools = llm.bindTools(tools);

async function llmCall(state) {
  const result = await llmWithTools.invoke([
    new SystemMessage(
      "You are a helpful assistant tasked with performing arithmetic operations. Use the available tools to solve mathematical problems."
    ),
    ...state.messages,
  ]);

  return { messages: [result] };
}

async function toolNode(state) {
  // Performs the tool call
  const results = [];
  const lastMessage = state.messages.at(-1);

  if (lastMessage?.tool_calls?.length) {
    for (const toolCall of lastMessage.tool_calls) {
      const tool = toolsByName[toolCall.name];
      const observation = await tool.invoke(toolCall.args);
      results.push(
        new ToolMessage({
          content: String(observation),
          tool_call_id: toolCall.id,
        })
      );
    }
  }

  return { messages: results };
}

// Conditional edge function to route to the tool node or end
function shouldContinue(state) {
  const messages = state.messages;
  const lastMessage = messages.at(-1);

  // If the LLM makes a tool call, then perform an action
  if (lastMessage?.tool_calls?.length) {
    return "Action";
  }
  // Otherwise, we stop (reply to the user)
  return "__end__";
}

const agentBuilder = new StateGraph(MessagesAnnotation)
  .addNode("LLM", llmCall)
  .addNode("tools", toolNode)
  .addEdge("__start__", "LLM")
  .addConditionalEdges("LLM", shouldContinue, {
    Action: "tools",
    __end__: "__end__",
  })
  .addEdge("tools", "LLM")
  .compile();

const messages = [
  new HumanMessage(
    "I have 2 apples and my friend hav e 4 apples, i gave me 2 apples to my friend and he split all of them into three equal parts in three baskets,how many apples are in each basket?"
  ),
];

const result = await agentBuilder.invoke({ messages });
const finalMessage = result.messages.at(-1);
console.log(`🤖 : ${finalMessage.content}`);
