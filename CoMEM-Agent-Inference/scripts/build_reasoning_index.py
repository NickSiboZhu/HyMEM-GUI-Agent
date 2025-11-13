#!/usr/bin/env python3
import argparse
import json
import os
import sys
import numpy as np
import faiss

# Ensure project root is on sys.path so 'memory' and other packages are importable
_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_current_dir)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from memory.help_functions import CLIPTextSimilarity


def _concat_text(it: dict) -> str:
    return "\n".join([
        it.get("title", ""),
        it.get("description", ""),
        it.get("content", ""),
        it.get("label", ""),
        it.get("domain", ""),
        it.get("dataset", ""),
    ])


def read_jsonl(path: str):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank_jsonl", required=True, help="Path to reasoning_bank.jsonl")
    ap.add_argument("--index_base", default="memory_index/reasoning_bank_text", help="Output base path")
    ap.add_argument("--clip", default="openai/clip-vit-base-patch32")
    args = ap.parse_args()

    items = read_jsonl(args.bank_jsonl)
    if not items:
        print("No items to index.")
        return
    texts = [_concat_text(i) for i in items]
    clip = CLIPTextSimilarity(model_name=args.clip)
    emb = clip.get_text_embeddings(texts)
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb.astype("float32"))
    os.makedirs(os.path.dirname(args.index_base), exist_ok=True)
    faiss.write_index(index, f"{args.index_base}.faiss")
    with open(f"{args.index_base}.json", "w", encoding="utf-8") as f:
        json.dump({"count": len(items)}, f)
    print(f"Indexed {len(items)} items.")


if __name__ == "__main__":
    main()


