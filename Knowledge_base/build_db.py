"""
build_db.py
- Scans knowledge_base/data/ for JSON files (one constitution per file)
- Normalizes into rows: id, country, section_path, text, metadata (JSON)
- Stores rows into SQLite (kb.sqlite)
- Computes sentence-transformers embeddings and stores FAISS index (vectors.index)
- Also stores a mapping file (id -> sqlite row id) for FAISS
"""

import os
import json
import sqlite3
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import faiss
import argparse

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DB_PATH = os.path.join(os.path.dirname(__file__), "kb.sqlite")
FAISS_INDEX_PATH = os.path.join(os.path.dirname(__file__), "vectors.index")
ID_MAP_PATH = os.path.join(os.path.dirname(__file__), "id_map.json")

MODEL_NAME = "all-MiniLM-L6-v2"  # small & fast
BATCH_SIZE = 64

def discover_json_files(data_dir=DATA_DIR):
    files = []
    for fname in os.listdir(data_dir):
        if fname.lower().endswith(".json"):
            files.append(os.path.join(data_dir, fname))
    return files

def flatten_document(doc_obj, country_label):
    """
    doc_obj: parsed JSON loaded from file; formats vary (we handle some common shapes)
    Returns list of dicts: { country, section_path, text, metadata }
    """
    rows = []

    def recurse(node, path):
        if node is None:
            return
        if isinstance(node, str):
            rows.append({"country": country_label, "section_path": " / ".join(path), "text": node, "metadata": {}})
            return
        if isinstance(node, list):
            for i, v in enumerate(node):
                recurse(v, path + [f"[{i}]"])
            return
        if isinstance(node, dict):
            # heuristic: known fields
            # Many of your uploaded files follow the ConSTITUTE structure: { "document": { "section": [...] } }
            # We'll try to extract textual content from keys like 'content', 'section', 'preamble', 'articles', etc.
            if "content" in node and isinstance(node["content"], str):
                # content often a paragraph
                rows.append({"country": country_label, "section_path": " / ".join(path + [node.get("title","")]), "text": node["content"], "metadata": node.get("metadata", {}) or {}})
            # recurse into 'section' or 'sections'
            for k in ["section", "sections", "article", "articles", "clauses", "items", "body", "preamble", "document", "articles"]:
                if k in node:
                    recurse(node[k], path + [k])
            # fallback: iterate all values
            for k, v in node.items():
                if k in ("content", "metadata", "section", "sections", "document"):
                    continue
                recurse(v, path + [k])
            return
        # fallback: stringify
        rows.append({"country": country_label, "section_path": " / ".join(path), "text": str(node), "metadata": {}})

    # If file is top-level list or dict
    if isinstance(doc_obj, list):
        recurse(doc_obj, [])
    elif isinstance(doc_obj, dict):
        # If file looks like {"preamble": "...", "articles": [...]}
        # Get a readable label
        top_label = doc_obj.get("title") or doc_obj.get("name") or doc_obj.get("country") or os.path.basename(country_label)
        recurse(doc_obj, [top_label])
    else:
        recurse(doc_obj, [])

    # filter very short texts
    filtered = [r for r in rows if isinstance(r.get("text"), str) and len(r["text"].strip()) >= 20]
    return filtered

def create_sqlite(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS clauses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_file TEXT,
        country TEXT,
        section_path TEXT,
        text TEXT,
        metadata TEXT
    )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_country ON clauses(country)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_text ON clauses(text)")
    conn.commit()
    return conn

def insert_rows(conn, rows, source_file):
    cur = conn.cursor()
    for r in rows:
        cur.execute("INSERT INTO clauses (source_file, country, section_path, text, metadata) VALUES (?, ?, ?, ?, ?)",
                    (source_file, r.get("country"), r.get("section_path"), r.get("text"), json.dumps(r.get("metadata") or {})))
    conn.commit()

def build_embeddings_and_faiss(conn, model_name=MODEL_NAME, index_path=FAISS_INDEX_PATH, id_map_path=ID_MAP_PATH):
    model = SentenceTransformer(model_name)
    cur = conn.cursor()
    cur.execute("SELECT id, text FROM clauses ORDER BY id")
    rows = cur.fetchall()
    ids = [r[0] for r in rows]
    texts = [r[1] for r in rows]
    # embed in batches
    vectors = []
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Embedding"):
        batch = texts[i:i+BATCH_SIZE]
        emb = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
        vectors.append(emb)
    if vectors:
        X = np.vstack(vectors).astype('float32')
    else:
        X = np.zeros((0, model.get_sentence_embedding_dimension()), dtype='float32')

    dim = X.shape[1]
    if X.shape[0] == 0:
        print("No rows to index.")
        return

    index = faiss.IndexFlatIP(dim)  # inner product for cosine if we normalize
    faiss.normalize_L2(X)
    index.add(X)
    faiss.write_index(index, index_path)

    # save id -> position mapping
    id_map = {str(i): int(idv) for i, idv in enumerate(ids)}
    with open(id_map_path, "w") as f:
        json.dump(id_map, f)
    print(f"FAISS index saved to {index_path}, id_map to {id_map_path}")

def main(data_dir=DATA_DIR, db_path=DB_PATH):
    conn = create_sqlite(db_path)
    files = discover_json_files(data_dir)
    if not files:
        print("No JSON files found in", data_dir)
        return
    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as fh:
            try:
                doc = json.load(fh)
            except Exception as e:
                print(f"ERROR parsing {fpath}: {e}")
                continue
        country_label = os.path.splitext(os.path.basename(fpath))[0]
        rows = flatten_document(doc, country_label)
        print(f"Inserting {len(rows)} rows from {fpath}")
        insert_rows(conn, rows, os.path.basename(fpath))
    # build embeddings + faiss
    build_embeddings_and_faiss(conn)
    conn.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=DATA_DIR)
    parser.add_argument("--db_path", default=DB_PATH)
    args = parser.parse_args()
    main(data_dir=args.data_dir, db_path=args.db_path)
