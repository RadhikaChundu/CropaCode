"""
build_index.py — Builds the FAISS vector index from knowledge_base.json
Run this once before starting the server: python build_index.py
"""

import json
import os
import pickle
import numpy as np

def build_index():
    print("🌾 KrishiSahay — Building FAISS Index")
    print("=" * 45)

    # Load knowledge base
    kb_path = os.path.join(os.path.dirname(__file__), "data", "knowledge_base.json")
    with open(kb_path, "r", encoding="utf-8") as f:
        knowledge = json.load(f)

    print(f"✅ Loaded {len(knowledge)} knowledge entries")

    # Build text chunks for embedding
    chunks = []
    metadata = []
    for item in knowledge:
        # Combine question + answer + tags for richer embedding
        text = f"{item['question']} {item['answer']} {' '.join(item['tags'])}"
        chunks.append(text)
        metadata.append({
            "id": item["id"],
            "category": item["category"],
            "crop": item["crop"],
            "question": item["question"],
            "answer": item["answer"],
            "tags": item["tags"]
        })

    print(f"📝 Created {len(chunks)} text chunks")
    print("⏳ Loading sentence-transformer model (first run downloads ~90MB)...")

    try:
        from sentence_transformers import SentenceTransformer
        import faiss

        model = SentenceTransformer("all-MiniLM-L6-v2")
        print("✅ Model loaded")

        print("⏳ Generating embeddings...")
        embeddings = model.encode(chunks, show_progress_bar=True, normalize_embeddings=True)
        embeddings = np.array(embeddings).astype("float32")

        print(f"✅ Embeddings shape: {embeddings.shape}")

        # Build FAISS IndexFlatIP (Inner Product = cosine similarity with normalized vectors)
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)

        print(f"✅ FAISS index built with {index.ntotal} vectors (dim={dimension})")

        # Save index and metadata
        models_dir = os.path.join(os.path.dirname(__file__), "models")
        os.makedirs(models_dir, exist_ok=True)

        faiss.write_index(index, os.path.join(models_dir, "faiss.index"))
        with open(os.path.join(models_dir, "metadata.pkl"), "wb") as f:
            pickle.dump(metadata, f)

        print(f"✅ Saved FAISS index → models/faiss.index")
        print(f"✅ Saved metadata  → models/metadata.pkl")
        print("\n🎉 Index build complete! You can now start the server.")

    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Run: pip install -r requirements.txt")
        return False

    return True


if __name__ == "__main__":
    build_index()
