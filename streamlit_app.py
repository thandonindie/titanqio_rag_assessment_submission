from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
import streamlit as st

from rag.pipeline import RagPipeline

load_dotenv()


DATASET_PATH = Path("data/titanqio_dataset.json")


@st.cache_resource
def load_pipeline() -> RagPipeline:
    pipeline = RagPipeline(DATASET_PATH)
    pipeline.ingest()
    return pipeline


def render_sources(response) -> None:
    if not response.retrieved:
        return

    with st.expander("Retrieved context", expanded=False):
        for item in response.retrieved:
            st.markdown(f"**{item.chunk.title}** · score `{item.score:.3f}`")
            st.write(item.chunk.text)


st.set_page_config(
    page_title="TitanQIO RAG Chatbot",
    page_icon="T",
    layout="centered",
)

st.title("TitanQIO RAG Chatbot")
st.caption("Ask questions about the supplied TitanQIO assessment dataset.")

pipeline = load_pipeline()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Ask me about TitanQIO's company overview, RAG approach, technology stack, use cases, or business scenario.",
            "response": None,
        }
    ]

with st.sidebar:
    st.header("Demo questions")
    demo_questions = [
        "What does TitanQIO specialise in?",
        "How does TitanQIO use RAG?",
        "What technologies are commonly used?",
        "What are the main use cases of TitanQIO systems?",
        "Describe a possible business scenario where this system is used.",
    ]
    selected_question = st.radio("Try one", demo_questions, index=None)
    ask_selected = st.button("Ask selected question", use_container_width=True)

    st.divider()
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["role"] == "assistant" and message.get("response") is not None:
            render_sources(message["response"])

prompt = st.chat_input("Ask a question about TitanQIO...")

if ask_selected and selected_question:
    prompt = selected_question

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt, "response": None})
    with st.chat_message("user"):
        st.write(prompt)

    response = pipeline.ask(prompt)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response.answer,
            "response": response,
        }
    )

    with st.chat_message("assistant"):
        st.write(response.answer)
        render_sources(response)
