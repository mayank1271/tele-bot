import os
import tempfile
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

from core.pdf_processor import (
    extract_and_chunk_document,
    MAX_PDF_BYTES,
    SUPPORTED_DOCUMENT_EXTENSIONS,
)
from core.vector_store import ChromaRAGStore
from core.qa_generator import generate_qa_jsonl
from core.llm_client import generate_text

load_dotenv(override=True)

st.set_page_config(page_title="PDF-to-Chatbot Kit", page_icon="🤖", layout="wide")
st.title("PDF-to-Chatbot Kit (RAG + Fine-Tune JSONL + Telegram)")

store = ChromaRAGStore()

tab1, tab2, tab3 = st.tabs(["1. Upload PDF & ChromaDB", "2. Generate Fine-Tune JSONL", "3. Chat & Test RAG"])

with tab1:
    st.subheader("Upload documents (100 MB total)")
    st.caption(f"Current ChromaDB chunks indexed: **{store.count()}**")
    uploaded = st.file_uploader(
        "Choose one or more PDF, Word, or text documents",
        type=sorted(extension.lstrip(".") for extension in SUPPORTED_DOCUMENT_EXTENSIONS),
        accept_multiple_files=True,
    )
    col1, col2 = st.columns(2)
    chunk_size = col1.number_input("Chunk Size", min_value=300, max_value=2000, value=900, step=100)
    chunk_overlap = col2.number_input("Chunk Overlap", min_value=0, max_value=500, value=150, step=25)

    if uploaded:
        total_size = sum(file.size for file in uploaded)
        st.caption(f"Selected: **{len(uploaded)} file(s)**, **{total_size / (1024 * 1024):.2f} MB**")

        if total_size > MAX_PDF_BYTES:
            st.error("The selected files exceed the combined 100 MB limit.")
        elif st.button("Extract & Index into ChromaDB", type="primary"):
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
                            text=f"Parsing file {file_index} of {total_files}; {remaining_files} remaining",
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
                            text=f"Indexed 0 of {len(all_chunks)} chunks; {len(all_chunks)} remaining",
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

                st.session_state["chunks"] = all_chunks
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

with tab2:
    st.subheader("Synthetic Q&A JSONL for Open-Source Fine-Tuning")
    chunks = st.session_state.get("chunks", [])
    if not chunks:
        st.info("Upload and index a PDF in Tab 1 first (or export from your current session).")
    else:
        c1, c2 = st.columns(2)
        pairs_per_chunk = c1.slider("Q&A Pairs per Chunk", 1, 5, 2)
        max_available_chunks = min(len(chunks), 200)
        if max_available_chunks == 1:
            c2.caption("Max Chunks to Process")
            max_chunks = 1
        else:
            max_chunks = c2.slider(
                "Max Chunks to Process",
                1,
                max_available_chunks,
                min(len(chunks), 20),
            )
        max_workers = st.slider(
            "Concurrent LLM requests",
            min_value=1,
            max_value=8,
            value=1,
            key="llm_concurrency",
            help="Start at 1 to reduce rate-limit errors. Increase only if your provider allows more concurrent requests.",
        )
        out_file = st.text_input("Output JSONL Path", value="./data/finetune_dataset.jsonl")

        if st.button("Generate JSONL Dataset", type="primary"):
            progress = st.progress(0, text="Preparing Q&A generation...")

            def update_progress(completed: int, total: int) -> None:
                progress.progress(completed / total, text=f"Processed {completed} of {total} chunks")

            with st.spinner("Generating instruction-tuning JSONL..."):
                stats = generate_qa_jsonl(
                    chunks,
                    out_file,
                    pairs_per_chunk=pairs_per_chunk,
                    max_chunks=max_chunks,
                    max_workers=max_workers,
                    progress_callback=update_progress,
                )
            st.success(f"Wrote {stats['records_written']} records to {stats['output_path']} (failed batches: {stats['chunks_failed']}).")
            if stats["errors"]:
                st.warning("Generation errors:\n\n" + "\n".join(f"- {error}" for error in stats["errors"]))
            if Path(out_file).exists():
                st.download_button(
                    "Download JSONL",
                    data=Path(out_file).read_bytes(),
                    file_name=Path(out_file).name,
                    mime="application/jsonl",
                )

with tab3:
    st.subheader("Ask Your PDF Knowledge Base")
    question = st.text_input("Enter your question")
    top_k = st.slider("Retrieved Chunks (top_k)", 1, 8, 4)

    if st.button("Ask Chatbot", type="primary") and question.strip():
        matches = store.query(question.strip(), top_k=top_k)
        context = "\n\n---\n\n".join(
            f"[Source: {m['metadata'].get('source')} | Page {m['metadata'].get('page')}]\n{m['text']}"
            for m in matches
        )
        prompt = f"Answer using ONLY the context below. If unknown, say you don't know.\n\nContext:\n{context}\n\nQuestion: {question}"
        with st.spinner("Generating answer..."):
            answer = generate_text(prompt=prompt, system_prompt="You are a grounded document assistant.", temperature=0.1)
        st.markdown("### Answer")
        st.write(answer)
        with st.expander("Retrieved Sources"):
            for m in matches:
                st.write(f"- **{m['metadata'].get('source')}** (Page {m['metadata'].get('page')}): {m['text'][:300]}...")
