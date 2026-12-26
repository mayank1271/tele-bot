import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from core.llm_client import generate_text
from core.pdf_processor import (
    MAX_PDF_BYTES,
    SUPPORTED_DOCUMENT_EXTENSIONS,
    extract_and_chunk_document,
)
from core.vector_store import ChromaRAGStore

st.set_page_config(page_title="PDF-to-Chatbot Kit", page_icon="🤖", layout="wide")

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=PROJECT_DIR / ".env", override=True)


@st.cache_resource(max_entries=1)
def _get_vector_store() -> ChromaRAGStore:
    return ChromaRAGStore()


st.title("PDF-to-Chatbot Kit (RAG + Telegram)")
store = _get_vector_store()
upload_tab, chat_tab = st.tabs(["1. Upload & Index", "2. RAG Chat"])

with upload_tab:
    st.subheader("Upload documents (100 MB total)")
    st.caption(f"Current ChromaDB chunks indexed: **{store.count()}**")
    uploaded = st.file_uploader(
        "Choose one or more PDF, Word, or text documents",
        type=sorted(extension.lstrip(".") for extension in SUPPORTED_DOCUMENT_EXTENSIONS),
        accept_multiple_files=True,
    )
    chunk_col, overlap_col = st.columns(2)
    chunk_size = chunk_col.number_input(
        "Chunk size", min_value=300, max_value=2000, value=900, step=100
    )
    chunk_overlap = overlap_col.number_input(
        "Chunk overlap", min_value=0, max_value=500, value=150, step=25
    )

    if uploaded:
        total_size = sum(file.size for file in uploaded)
        st.caption(
            f"Selected: **{len(uploaded)} file(s)**, "
            f"**{total_size / (1024 * 1024):.2f} MB**"
        )

        if total_size > MAX_PDF_BYTES:
            st.error("The selected files exceed the combined 100 MB limit.")
        elif st.button("Extract & index into ChromaDB", type="primary"):
            all_chunks = []
            temp_paths = []
            processed_names = []
            failed_names = []

            try:
                with st.status("Parsing uploaded documents...", expanded=True) as processing_status:
                    total_files = len(uploaded)
                    parsing_progress = st.progress(
                        0,
                        text=f"Parsed 0 of {total_files} files; {total_files} remaining",
                    )

                    for file_index, uploaded_file in enumerate(uploaded, start=1):
                        remaining_files = total_files - file_index + 1
                        parsing_progress.progress(
                            (file_index - 1) / total_files,
                            text=f"Parsing file {file_index} of {total_files}; "
                            f"{remaining_files} remaining",
                        )
                        suffix = Path(uploaded_file.name).suffix.lower() or ".txt"
                        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                            tmp.write(uploaded_file.getbuffer())
                            temp_paths.append(tmp.name)

                        try:
                            file_chunks = extract_and_chunk_document(
                                temp_paths[-1],
                                chunk_size=int(chunk_size),
                                chunk_overlap=int(chunk_overlap),
                                source_name=uploaded_file.name,
                            )
                            all_chunks.extend(file_chunks)
                            processed_names.append(uploaded_file.name)
                        except Exception as exc:
                            failed_names.append(f"{uploaded_file.name}: {exc}")

                        parsing_progress.progress(
                            file_index / total_files,
                            text=f"Parsed {file_index} of {total_files} files; "
                            f"{total_files - file_index} remaining",
                        )

                    added = 0
                    if all_chunks:
                        processing_status.update(
                            label=f"Indexing {len(all_chunks)} text chunks into ChromaDB...",
                            state="running",
                        )
                        indexing_progress = st.progress(
                            0,
                            text=f"Indexed 0 of {len(all_chunks)} chunks; "
                            f"{len(all_chunks)} remaining",
                        )

                        def update_indexing_progress(completed: int, total: int) -> None:
                            indexing_progress.progress(
                                completed / total,
                                text=f"Indexed {completed:,} of {total:,} chunks; "
                                f"{total - completed:,} remaining",
                            )

                        try:
                            added = store.add_chunks(
                                all_chunks,
                                progress_callback=update_indexing_progress,
                            )
                        except Exception:
                            processing_status.update(
                                label="Indexing failed",
                                state="error",
                            )
                            raise

                    if failed_names:
                        processing_status.update(
                            label=f"Processing finished with {len(failed_names)} file error(s)",
                            state="error",
                        )
                    elif all_chunks:
                        processing_status.update(
                            label=f"Processing complete: indexed {added} chunks",
                            state="complete",
                        )
                    else:
                        processing_status.update(
                            label="Processing finished; no text chunks were found",
                            state="error",
                        )

                if processed_names:
                    st.success(
                        f"Indexed {added} chunks from {len(processed_names)} file(s): "
                        + ", ".join(processed_names)
                    )
                if failed_names:
                    st.error(
                        "Could not parse:\n\n"
                        + "\n".join(f"- {failure}" for failure in failed_names)
                    )
            finally:
                for temp_path in temp_paths:
                    Path(temp_path).unlink(missing_ok=True)

with chat_tab:
    st.subheader("Ask your indexed documents")
    question = st.text_input("Enter your question", key="chat_question")
    top_k = st.slider("Retrieved chunks", 1, 8, 4)

    if st.button("Ask with RAG", type="primary") and question.strip():
        matches = store.query(question.strip(), top_k=top_k)
        if not matches:
            st.info("No matching document passages were found.")
        else:
            context = "\n\n---\n\n".join(
                f"[Source: {match['metadata'].get('source')} | "
                f"Page {match['metadata'].get('page')}]\n{match['text']}"
                for match in matches
            )
            prompt = (
                "Answer using ONLY the context below. If unknown, say you don't know.\n\n"
                f"Context:\n{context}\n\nQuestion: {question}"
            )
            provider = os.getenv("RAG_LLM_PROVIDER", "groq").strip().lower()
            if provider not in {"openai", "groq", "ollama"}:
                st.error("RAG_LLM_PROVIDER must be openai, groq, or ollama.")
            else:
                with st.spinner("Searching ChromaDB and generating an answer..."):
                    answer = generate_text(
                        prompt=prompt,
                        system_prompt="You are a grounded document assistant.",
                        temperature=0.1,
                        provider_override=provider,
                    )
                st.markdown("### Answer")
                st.write(answer)
                with st.expander("Retrieved sources"):
                    for match in matches:
                        st.write(
                            f"- **{match['metadata'].get('source')}** "
                            f"(Page {match['metadata'].get('page')}): "
                            f"{match['text'][:300]}..."
                        )
