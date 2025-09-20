"""
retriever.py
- Provides functions for other services (chatbot backend) to call:
    - retrieve(query, k=5, mode='hybrid', country=None)
- Exposes a small Flask API:
    POST /retrieve  { "query": "...", "k": 5, "mode": "hybrid", "country": "India" }
  returns JSON list: [{id, country, section_path, text, metadata, score}, ...]
"""

import os
import json
from flask import Flask, request, jsonify
from flask_cors import CORS
from .search import keyword_search, semantic_search, hybrid_search

app = Flask(__name__)
CORS(app)

def retrieve(query, k=5, mode="hybrid", country=None):
    """
    Main retriever function for chatbot to call.
    - mode: "keyword" | "semantic" | "hybrid"
    - returns list of dicts {id, country, section_path, text, metadata, score}
    """
    if not query or not query.strip():
        return []

    mode = (mode or "hybrid").lower()
    if mode == "keyword":
        results = keyword_search(query, k=k, country=country)
        # assign a uniform score for keyword-only results
        for r in results:
            r["score"] = 1.0
        return results
    elif mode == "semantic":
        return semantic_search(query, k=k)
    elif mode == "hybrid":
        return hybrid_search(query, k=k)
    else:
        raise ValueError("Unknown retrieval mode: " + mode)

@app.route("/retrieve", methods=["POST"])
def retrieve_route():
    """
    POST payload:
    {
      "query": "right to protest",
      "k": 5,
      "mode": "hybrid",
      "country": "India"  # optional
    }
    Response:
    { "results": [ ... ] }
    """
    payload = request.get_json(force=True)
    query = payload.get("query")
    k = int(payload.get("k", 5))
    mode = payload.get("mode", "hybrid")
    country = payload.get("country")
    try:
        results = retrieve(query, k=k, mode=mode, country=country)
        return jsonify({"results": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # For local testing only; use gunicorn or similar in production
    port = int(os.environ.get("PORT", 5002))
    app.run(host="0.0.0.0", port=port, debug=True)
