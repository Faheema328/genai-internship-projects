import streamlit as st
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"
PRICE_IN, PRICE_OUT = 0.30, 2.50

st.set_page_config(page_title="AI Chat Assistant", page_icon="💬")
st.title("💬 AI Chat Assistant")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.cost = 0.0

with st.sidebar:
    st.header("Settings")
    system_prompt = st.text_area(
        "Custom instructions",
        "You are a helpful career coach for IT freshers. Answer in under 60 words.",
    )
    temp = st.slider("Temperature", 0.0, 1.0, 0.5)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.session_state.cost = 0.0
        st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])

if prompt := st.chat_input("Type your message..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    contents = [
        types.Content(role="user" if m["role"] == "user" else "model",
                      parts=[types.Part(text=m["content"])])
        for m in st.session_state.messages
    ]
    try:
        r = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(system_instruction=system_prompt, temperature=temp),
        )
        reply = r.text or "(The model returned an empty reply. Please try again.)"
        usage = r.usage_metadata
        tokens_in = (usage.prompt_token_count or 0) if usage else 0
        tokens_out = (usage.candidates_token_count or 0) if usage else 0
        st.session_state.cost += (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1_000_000

        st.session_state.messages.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.write(reply)
    except Exception as e:
        # Show the REAL error so we can fix it (remove this line later if you want a clean UI)
        print("GEMINI ERROR:", repr(e))
        st.error(f"Sorry, something went wrong.\n\nDetails: {type(e).__name__}: {e}")
        # Remove the unanswered user message so the chat history stays valid
        st.session_state.messages.pop()

st.sidebar.caption(f"Estimated session cost: ${st.session_state.cost:.6f}")