import ast
import operator
from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"
MAX_STEPS = 5  # safety: cap the agent loop

st.set_page_config(page_title="AI Agent", page_icon="🤖")
st.title("🤖 AI Agent with Tools")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


# ---------- TOOLS (normal Python functions) ----------
def calculator(expression: str) -> str:
    """Safely evaluate a math expression like '2345 * 678'."""
    ops = {
        ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg,
    }

    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.operand))
        raise ValueError("Unsupported expression")

    try:
        return str(ev(ast.parse(expression, mode="eval").body))
    except Exception:
        return "Error: could not calculate that expression."


def get_current_time(timezone: str) -> str:
    """Get the current time in an IANA timezone like 'Asia/Kolkata'."""
    try:
        return datetime.now(ZoneInfo(timezone)).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return "Error: unknown timezone."


TOOLS = {"calculator": calculator, "get_current_time": get_current_time}

# ---------- TOOL DESCRIPTIONS (what the model sees) ----------
declarations = [
    types.FunctionDeclaration(
        name="calculator",
        description="Evaluate a math expression exactly. Use for any arithmetic.",
        parameters=types.Schema(
            type="OBJECT",
            properties={"expression": types.Schema(type="STRING", description="e.g. 2345 * 678")},
            required=["expression"],
        ),
    ),
    types.FunctionDeclaration(
        name="get_current_time",
        description="Get the current date and time in a given IANA timezone.",
        parameters=types.Schema(
            type="OBJECT",
            properties={"timezone": types.Schema(type="STRING", description="e.g. Asia/Kolkata")},
            required=["timezone"],
        ),
    ),
]
config = types.GenerateContentConfig(
    system_instruction="You are a helpful agent. Use tools for math and time. Be concise.",
    tools=[types.Tool(function_declarations=declarations)],
    temperature=0.2,
)

# ---------- AGENT LOOP ----------
def run_agent(task: str):
    contents = [types.Content(role="user", parts=[types.Part(text=task)])]
    log = []
    for step in range(MAX_STEPS):
        r = client.models.generate_content(model=MODEL, contents=contents, config=config)
        parts = r.candidates[0].content.parts
        calls = [p.function_call for p in parts if p.function_call]
        if not calls:                                   # no tool needed -> final answer
            return r.text, log
        contents.append(r.candidates[0].content)        # keep the model's request in memory
        results = []
        for c in calls:                                 # run each requested tool
            output = TOOLS[c.name](**dict(c.args)) if c.name in TOOLS else "Error: unknown tool."
            log.append(f"Step {step + 1}: {c.name}({dict(c.args)}) -> {output}")
            results.append(types.Part.from_function_response(name=c.name, response={"result": output}))
        contents.append(types.Content(role="user", parts=results))
    return "Stopped: reached the maximum number of steps.", log


# ---------- UI ----------
task = st.text_input("Give the agent a task", "What is 2345 * 678, and what time is it in Chennai?")
if st.button("Run agent") and task:
    with st.spinner("Agent is working..."):
        try:
            answer, log = run_agent(task)
        except Exception:
            answer, log = "Sorry, the service is busy. Please try again.", []
    st.subheader("Answer")
    st.write(answer)
    with st.expander("Agent steps (tool calls)"):
        for line in log:
            st.code(line)