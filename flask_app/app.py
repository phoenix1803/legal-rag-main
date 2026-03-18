from pathlib import Path
import json

import faiss
import joblib
import numpy as np
from flask import Flask, render_template, request

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "rag_store"

app = Flask(__name__)

index = faiss.read_index(str(ART / "faiss.index"))
vectorizer = joblib.load(ART / "tfidf_vectorizer.pkl")
with (ART / "id_to_chunk.json").open("r", encoding="utf-8") as f:
    id_to_chunk = {int(k): v for k, v in json.load(f).items()}

chunk_map = {}
with (ART / "chunks.jsonl").open("r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        chunk_map[obj["chunk_id"]] = obj


def search(query: str, top_k: int = 5):
    q = vectorizer.transform([query]).astype(np.float32).toarray()
    faiss.normalize_L2(q)
    scores, ids = index.search(q, top_k)
    results = []
    for score, idx in zip(scores[0], ids[0]):
        chunk_id = id_to_chunk.get(int(idx))
        if chunk_id is None:
            continue
        chunk = chunk_map[chunk_id]
        results.append(
            {
                "score": float(score),
                "doc_id": chunk["doc_id"],
                "doc_name": chunk["doc_name"],
                "section_type": chunk["section_type"],
                "text": chunk["text"][:1200],
            }
        )
    return results


@app.route("/", methods=["GET", "POST"])
def home():
    query = ""
    results = []
    if request.method == "POST":
        query = request.form.get("query", "").strip()
        if query:
            results = search(query)
    return render_template("index.html", query=query, results=results)


if __name__ == "__main__":
    app.run(debug=True)
