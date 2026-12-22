import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from core.llm_client import generate_text, try_parse_json_array

SYSTEM_PROMPT = (
    "You are a dataset engineer. Given a document excerpt, generate factual question-answer pairs "
    "strictly grounded in the excerpt. Return ONLY a valid JSON array of objects with keys "
    "'instruction', 'input', and 'output'."
)


def _generate_chunk_pairs(
    chunk: Dict, pairs_per_chunk: int
) -> Tuple[List[Dict], Optional[str]]:
    prompt = (
        f"Generate {pairs_per_chunk} concise, accurate Q&A pairs from this text:\n"
        f"Source: {chunk['metadata'].get('source')} (Page {chunk['metadata'].get('page')})\n"
        f"Text:\n{chunk['text']}"
    )
    try:
        raw = generate_text(prompt=prompt, system_prompt=SYSTEM_PROMPT, temperature=0.2)
        pairs = try_parse_json_array(raw)
        records = []
        for item in pairs:
            if not isinstance(item, dict):
                continue
            inst = str(item.get("instruction", "")).strip()
            out = str(item.get("output", "")).strip()
            inp = str(item.get("input", "")).strip()
            if inst and out:
                records.append(
                    {
                        "instruction": inst,
                        "input": inp,
                        "output": out,
                        "source": chunk["metadata"].get("source"),
                        "page": chunk["metadata"].get("page"),
                    }
                )
        return records, None
    except Exception as exc:
        return [], str(exc).strip() or exc.__class__.__name__


def generate_qa_jsonl(
    chunks: List[Dict],
    output_jsonl_path: str,
    pairs_per_chunk: int = 2,
    max_chunks: int = 50,
    max_workers: int = 1,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict:
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1.")

    out_path = Path(output_jsonl_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    selected = chunks[:max_chunks]
    written = 0
    failed = 0
    errors = []

    with out_path.open("w", encoding="utf-8") as f:
        worker_count = min(max_workers, len(selected)) or 1
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            results = executor.map(
                _generate_chunk_pairs,
                selected,
                [pairs_per_chunk] * len(selected),
            )
            for completed, result in enumerate(results, start=1):
                records, error = result
                if error:
                    failed += 1
                    if len(errors) < 3:
                        errors.append(error)
                for record in records:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    written += 1
                if progress_callback:
                    progress_callback(completed, len(selected))

    return {
        "output_path": str(out_path),
        "records_written": written,
        "chunks_failed": failed,
        "errors": errors,
    }
