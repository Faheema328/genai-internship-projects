import numpy as np
import streamlit as st
from pathlib import Path
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"

st.set_page_config(page_title="Chat With Your Documents", page_icon="📄")
st.title("📄 Chat With Your Documents (RAG)")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


def chunk_text(text, size=500, overlap=100):
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def embed(texts):
    vectors = []
    for i in range(0, len(texts), 50):
        r = client.models.embed_content(model=EMBED_MODEL, contents=texts[i:i + 50])
        vectors.extend(e.values for e in r.embeddings)
    return np.array(vectors)


def build_index(text):
    chunks = chunk_text(text)
    return chunks, embed(chunks)


def retrieve(question, chunks, vectors, k=3):
    q = embed([question])[0]
    sims = vectors @ q / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q))
    top = np.argsort(sims)[::-1][:k]
    return [(chunks[i], float(sims[i])) for i in top]


# Document source: upload or default sample
uploaded = st.sidebar.file_uploader("Upload a .txt file", type="txt")

if uploaded is not None:
    text = uploaded.getvalue().decode("utf-8")
else:
    sample_path = Path(__file__).parent / "sample_docs" / "notes.txt"
    text = sample_path.read_text(encoding="utf-8")

chunks, vectors = build_index(text)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "retrieved" in message:
            with st.expander("Retrieved chunks (sources)"):
                for i, (chunk, score) in enumerate(message["retrieved"][:3], start=1):
                    st.markdown(f"**Chunk {i} - similarity: {score:.4f}**")
                    st.write(chunk)

prompt = st.chat_input("Ask a question about the document")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    retrieved = retrieve(prompt, chunks, vectors)
    context = "\n\n".join(chunk for chunk, _ in retrieved)
    answer_prompt = (
        "Answer the question using only the context below. "
        "If the context does not contain the answer, say that it does not.\n\n"
        f"Context:\n{context}\n\nQuestion: {prompt}"
    )

    response = client.models.generate_content(model=MODEL, contents=answer_prompt)
    answer = response.text

    st.session_state.messages.append({"role": "assistant", "content": answer, "retrieved": retrieved})
    with st.chat_message("assistant"):
        st.markdown(answer)
        with st.expander("Retrieved chunks (sources)"):
            for i, (chunk, score) in enumerate(retrieved[:3], start=1):
                st.markdown(f"**Chunk {i} - similarity: {score:.4f}**")
                st.write(chunk)