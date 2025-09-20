"""
search.py
- keyword_search(query): simple SQL LIKE-based search with pagination
- semantic_search(query): uses FAISS + sentence-transformers to return nearest clauses
- hybrid_search(query): combine both (weighted)
"""

import os
import json
import sqlite3
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

BASE = os.path.dirname(__file__)
DB_PATH = os.path.join(BASE, "kb.sqlite")
FAISS_INDEX_PATH = os.path.join(BASE, "vectors.index")
ID_MAP_PATH = os.path.join(BASE, "id_map.json")

MODEL_NAME = "all-MiniLM-L6-v2"

# load model & index lazily
_model = None
_index = None
_id_map = None
_dim = None

def _ensure_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model

def _ensure_index():
    global _index, _id_map
    if _index is None:
        if not os.path.exists(FAISS_INDEX_PATH):
            raise RuntimeError("FAISS index missing. Run build_db.py first.")
        _index = faiss.read_index(FAISS_INDEX_PATH)
        with open(ID_MAP_PATH, "r") as fh:
            _id_map = json.load(fh)  # position -> sqlite id (as strings)
    return _index, _id_map

def keyword_search(query, k=10, country=None):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    q = "%" + query.replace("%", "\\%").replace("_", "\\_") + "%"
    sql = "SELECT id, country, section_path, text, metadata FROM clauses WHERE text LIKE ? ESCAPE '\\' "
    params = [q]
    if country:
        sql += "AND country = ? "
        params.append(country)
    sql += "LIMIT ?"
    params.append(k)
    cur.execute(sql, params)
    rows = cur.fetchall()
    conn.close()
    results = []
    for r in rows:
        results.append({
            "id": r[0],
            "country": r[1],
            "section_path": r[2],
            "text": r[3],
            "metadata": json.loads(r[4]) if r[4] else {}
        })
    return results

def semantic_search(query, k=10):
    model = _ensure_model()
    index, id_map = _ensure_index()
    q_emb = model.encode([query], convert_to_numpy=True).astype('float32')
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, k)  # D: similarity scores (inner product)
    D = D[0].tolist()
    I = I[0].tolist()
    results = []
    # load the sql rows for returned IDs
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    # id_map maps position -> sqlite id
    for pos, score in zip(I, D):
        if pos < 0:
            continue
        sqlite_id = id_map.get(str(pos))
        if not sqlite_id:
            continue
        cur.execute("SELECT id, country, section_path, text, metadata FROM clauses WHERE id = ?", (sqlite_id,))
        r = cur.fetchone()
        if not r:
            continue
        results.append({
            "id": r[0],
            "country": r[1],
            "section_path": r[2],
            "text": r[3],
            "metadata": json.loads(r[4]) if r[4] else {},
            "score": float(score)
        })
    conn.close()
    return results

def hybrid_search(query, k=5, weight_semantic=0.7):
    """
    Performs both semantic and keyword search and merges results.
    weight_semantic: [0..1] how much to trust semantic score vs keyword (simple scheme).
    """
    kw = keyword_search(query, k=k*3)  # expand
    sem = semantic_search(query, k=k*3)
    # normalize semantic scores (they're inner products after normalization => cosine similarity in [-1,1])
    sem_scores = [(r["id"], r["score"]) for r in sem]
    # convert kw to simple binary relevance (1 if query substring in text)
    kw_scores = []
    qlow = query.lower()
    for r in kw:
        s = 1.0 if qlow in (r["text"] or "").lower() else 0.5
        kw_scores.append((r["id"], s))
    # combine into dict
    combined = {}
    for id_, s in sem_scores:
        combined[id_] = {"semantic": s, "kw": 0.0}
    for id_, s in kw_scores:
        if id_ in combined:
            combined[id_]["kw"] = max(combined[id_]["kw"], s)
        else:
            combined[id_] = {"semantic": 0.0, "kw": s}
    # compute final score
    final = []
    for id_, comps in combined.items():
        final_score = weight_semantic * comps["semantic"] + (1 - weight_semantic) * comps["kw"]
        final.append((id_, final_score))
    final.sort(key=lambda x: x[1], reverse=True)
    top = final[:k]
    # fetch rows
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    results = []
    for sid, score in top:
        cur.execute("SELECT id, country, section_path, text, metadata FROM clauses WHERE id = ?", (sid,))
        r = cur.fetchone()
        if not r:
            continue
        results.append({
            "id": r[0],
            "country": r[1],
            "section_path": r[2],
            "text": r[3],
            "metadata": json.loads(r[4]) if r[4] else {},
            "score": float(score)
        })
    conn.close()
    return results
