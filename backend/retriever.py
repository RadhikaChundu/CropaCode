"""
backend/retriever.py — FAISS-based semantic search retriever
"""

import os
import pickle
import numpy as np
from typing import List, Dict, Any


class KrishiRetriever:
    """Loads FAISS index and retrieves relevant knowledge chunks."""

    def __init__(self, top_k: int = 3):
        self.top_k = top_k
        self.index = None
        self.metadata = []
        self.model = None
        self._loaded = False

    def load(self):
        """Load FAISS index, metadata, and embedding model."""
        if self._loaded:
            return True

        models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
        index_path = os.path.join(models_dir, "faiss.index")
        meta_path  = os.path.join(models_dir, "metadata.pkl")

        if not os.path.exists(index_path):
            print("⚠️  FAISS index not found. Running in fallback mode.")
            return False

        try:
            import faiss
            from sentence_transformers import SentenceTransformer

            self.index = faiss.read_index(index_path)
            with open(meta_path, "rb") as f:
                self.metadata = pickle.load(f)

            self.model = SentenceTransformer("all-MiniLM-L6-v2")
            self._loaded = True
            print(f"✅ Retriever loaded: {self.index.ntotal} indexed chunks")
            return True

        except Exception as e:
            print(f"❌ Retriever load error: {e}")
            return False

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        """Retrieve top-K relevant knowledge entries for a query."""
        if not self._loaded:
            return []

        try:
            # Embed query
            query_vec = self.model.encode([query], normalize_embeddings=True)
            query_vec = np.array(query_vec).astype("float32")

            # Search
            scores, indices = self.index.search(query_vec, self.top_k)

            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx == -1:
                    continue
                entry = self.metadata[idx].copy()
                entry["score"] = float(score)
                results.append(entry)

            return results

        except Exception as e:
            print(f"❌ Retrieval error: {e}")
            return []

    def keyword_fallback(self, query: str) -> List[Dict[str, Any]]:
        """Keyword-based fallback when FAISS is not available."""
        query_lower = query.lower()
        results = []
        for entry in self.metadata:
            score = 0
            # Check tags
            for tag in entry.get("tags", []):
                if tag.lower() in query_lower:
                    score += 2
            # Check question words
            for word in entry.get("question", "").lower().split():
                if len(word) > 4 and word in query_lower:
                    score += 1
            if score > 0:
                entry_copy = entry.copy()
                entry_copy["score"] = score / 10.0
                results.append(entry_copy)

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:self.top_k]


# Singleton instance
retriever = KrishiRetriever(top_k=3)
