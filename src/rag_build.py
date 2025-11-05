#!/usr/bin/env python
"""Build a FAISS index over local KB documents.
Offline only: requires pre-downloaded sentence-transformers model.
"""
import json, os, sys
import faiss
from typing import List
from pathlib import Path

MODEL_NAME = "all-MiniLM-L6-v2"  # expected directory under models/embeddings/
LOCAL_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "embeddings" / MODEL_NAME
KB_DIR = Path(__file__).resolve().parent.parent / "kb"
INDEX_PATH = Path(__file__).resolve().parent.parent / "kb.index"
TEXT_PATH = Path(__file__).resolve().parent.parent / "kb_text.json"


def load_docs() -> List[str]:
    # layer rules
    layer_rules = json.load(open(KB_DIR / "layer_rules.json", "r", encoding="utf-8"))
    docs = []
    for k, v in layer_rules.items():
        docs.append(f"LAYER_RULE: if layer=={k} => role={v}")
    # examples
    with open(KB_DIR / "examples.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            docs.append(f"EXAMPLE: {line}")
    # negatives
    with open(KB_DIR / "negatives.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            docs.append(f"NEGATIVE: {line}")
    return docs


def ensure_local_model():
    if not LOCAL_MODEL_DIR.exists():
        print(f"ERROR: Local embedding model directory not found: {LOCAL_MODEL_DIR}\n"\
              f"Offline requirement enforced. Please manually download the sentence-transformers/{MODEL_NAME} model "\
              f"and place its extracted files under {LOCAL_MODEL_DIR}.")
        sys.exit(1)


def load_model():
    ensure_local_model()
    # Lazy import to avoid cost if model missing
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(LOCAL_MODEL_DIR))
    return model


def main():
    docs = load_docs()
    if not docs:
        print("No documents found.")
        return
    model = load_model()
    embeddings = model.encode(docs, convert_to_numpy=True, normalize_embeddings=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, str(INDEX_PATH))
    json.dump(docs, open(TEXT_PATH, "w", encoding="utf-8"), indent=2)
    print(f"Indexed {len(docs)} KB documents → {INDEX_PATH.name} & {TEXT_PATH.name}")

if __name__ == "__main__":
    main()
