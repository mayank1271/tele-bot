import os
from typing import Callable, Dict, List, Optional
import chromadb
from sentence_transformers import SentenceTransformer


class ChromaRAGStore:
    def __init__(self, persist_dir: str = None, collection_name: str = None, embedding_model: str = None):
        self.persist_dir = persist_dir or os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
        self.collection_name = collection_name or os.getenv("COLLECTION_NAME", "pdf_knowledge_base")
        self.embedding_model_name = embedding_model or os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        os.makedirs(self.persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.embedder = SentenceTransformer(self.embedding_model_name)
        self.collection = self.client.get_or_create_collection(name=self.collection_name)

    def add_chunks(
        self,
        chunks: List[Dict],
        batch_size: int = 128,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> int:
        if not chunks:
            return 0
        total_added = 0
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            ids = [c["id"] for c in batch]
            docs = [c["text"] for c in batch]
            metas = [c["metadata"] for c in batch]
            embeddings = self.embedder.encode(docs, normalize_embeddings=True).tolist()
            self.collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
            total_added += len(batch)
            if progress_callback:
                progress_callback(total_added, len(chunks))
        return total_added

    def query(self, question: str, top_k: int = 4) -> List[Dict]:
        q_emb = self.embedder.encode([question], normalize_embeddings=True).tolist()
        results = self.collection.query(query_embeddings=q_emb, n_results=top_k)
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        items = []
        for doc, meta, dist in zip(docs, metas, distances):
            items.append({"text": doc, "metadata": meta or {}, "distance": dist})
        return items

    def count(self) -> int:
        return self.collection.count()
