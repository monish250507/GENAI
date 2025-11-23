# Demystifying Legal Documents Using GEN AI  
*A domain-focused AI system that simplifies, explains, and answers questions about legal documents.*

---

## Overview  
Legal documents are dense, jargon-heavy, and hard for non-experts to understand.  
This project solves that by providing an AI-powered web application that:

- Accepts **PDF, DOCX, and TXT** legal documents  
- Extracts and preprocesses text  
- Summarizes and **simplifies legal jargon into plain language**  
- Highlights key clauses, obligations, dates, and penalties  
- Supports **interactive Q&A** based on the document’s content  
- Allows downloading AI-generated summaries and answers as PDFs  
- Includes an optional **admin dashboard** for analytics

This is not a generic summarizer — it is a **legal-domain RAG system** designed for clarity, accuracy, and usability.

---

## Architecture

### High-Level Pipeline  
1. **Upload Document**  
   - PDF, DOCX, TXT supported.

2. **Document Parsing**  
   - `PyMuPDF`, `pdfplumber`, `python-docx`  
   - `Tesseract OCR` for scanned documents.

3. **Text Chunking & Preprocessing**  
   - LangChain text splitters.  
   - Semantic or sentence-level chunking.

4. **Embedding Generation**  
   - `SentenceTransformers` (MiniLM / mpnet)  
   - or OpenAI embeddings.  
   - Stored in FAISS vector database.

5. **Context Retrieval**  
   - Relevant text chunks selected based on user queries.

6. **LLM Generation**  
   Models used: **GPT-4o / GPT-4-Turbo**  
   - Simplification  
   - Summaries  
   - Clause explanation  
   - Q&A based on retrieved context

7. **Output Rendering**  
   - Clause highlighting  
   - Plain-language explanation  
   - Summary & Q&A PDF export

---

## Key Features

### **1. Plain-Language Legal Simplification**
Transforms complex legal language into simple, understandable English.

### **2. Context-Aware Q&A**
Users can ask:
- *“What penalties apply for late payment?”*  
- *“What obligations do I have?”*  
- *“What rights am I giving up in clause 4?”*

The system retrieves document context and answers accurately.

### **3. Clause & Obligation Extraction**
Using spaCy Legal NER + Legal-BERT + LLM prompts, it extracts:
- Parties involved  
- Key dates & deadlines  
- Obligations  
- Penalties  
- Renewal or termination terms  
- Confidentiality clauses  

### **4. Multi-Format File Support**
Seamlessly handles PDF, DOCX, and TXT.

### **5. Downloadable AI Outputs**
Users can download:
- Summaries  
- Explanations  
- Q&A responses  
as cleanly formatted PDF files.

### **6. Admin Dashboard (Prototype)**
Track:
- Usage analytics  
- Document statistics  
- AI performance  

---

## Why This Project Is Unique
- **Domain-specific** legal understanding — not generic summarization.  
- AI highlights obligations and clauses **line-by-line**.  
- Fully interactive understanding through **retrieval-based Q&A**.  
- Complete workflow:  
  **Upload → Parse → Simplify → Summarize → Q&A → Export**  
- Designed for real legal usability, not just a demo.

---

## Tech Stack

### **Frontend**
- React / Streamlit  
- TailwindCSS  

### **Backend**
- Python  
- Flask / FastAPI  

### **NLP & AI**
- PyMuPDF, pdfplumber, python-docx  
- Tesseract OCR  
- SentenceTransformers (MiniLM / mpnet)  
- FAISS vector store  
- GPT-4o / GPT-4-Turbo  
- spaCy Legal NER  
- Legal-BERT (HuggingFace)

### **Utilities**
- LangChain (chunking + RAG pipeline)  
- ReportLab / pdfkit (PDF export)

---

## MVP Scope  
The core Minimum Viable Product includes:

✔ Upload legal documents  
✔ Parse + preprocess + embed  
✔ Summarize in simple English  
✔ Extract important clauses  
✔ Provide Q&A grounded in context  
✔ Basic frontend UI  
✔ Downloadable PDF summaries  


---

## Future Enhancements  
- Contract risk scoring  
- Contradiction detection between clauses  
- Timeline & obligation mapping  
- Multi-document comparison  
- Fine-tuned legal LLM  
- Complete autonomous agent workflow  
- Robust admin analytics  
- Document versioning & audit logs  

---

## Architecture Diagram
<img width="1536" height="1024" alt="ChatGPT Image Nov 23, 2025, 09_27_26 AM" src="https://github.com/user-attachments/assets/6f68ae86-7b09-48cf-8bf0-bde6efe7da20" />

