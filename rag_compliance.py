"""
rag_compliance.py
------------------
Stage 5: NLP & RAG Audit - fully FREE, runs locally, no API key/cost.

Stack:
  - Embeddings : sentence-transformers/all-MiniLM-L6-v2 (free, local, ~80MB)
  - Vector DB  : FAISS (open-source, in-memory/on-disk)
  - LLM        : Ollama running Llama-3 (8B) or Mistral (7B) locally
                 -> https://ollama.com  (`ollama pull llama3` — free, no API key)

This gives you the same "code-grounded RAG engine" from the pitch deck
without any paid API (no OpenAI/Anthropic key needed for this module).

Setup (one-time, local machine):
    1. Install Ollama: https://ollama.com/download
    2. `ollama pull llama3`      (or `ollama pull mistral`)
    3. `ollama serve`            (runs a local free LLM server on :11434)
    4. pip install -r requirements.txt
"""

import json
from pathlib import Path
from typing import List

import ollama
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.docstore.document import Document


class ComplianceRAG:
    def __init__(
        self,
        clauses_path: str = "sample_code_clauses.json",
        llm_model: str = "llama3",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.llm_model = llm_model
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.vectorstore = self._build_index(clauses_path)

    def _build_index(self, clauses_path: str) -> FAISS:
        data = json.loads(Path(clauses_path).read_text())
        docs = [
            Document(
                page_content=f"[{c['code']} {c['clause']}] {c['topic']}: {c['text']}",
                metadata=c,
            )
            for c in data
        ]
        return FAISS.from_documents(docs, self.embeddings)

    def retrieve(self, defect_description: str, k: int = 3) -> List[Document]:
        return self.vectorstore.similarity_search(defect_description, k=k)

    def generate_audit_note(self, defect_description: str, measurement: dict) -> str:
        """
        Retrieves the most relevant code clauses, then asks a locally-running
        free LLM (via Ollama) to write a short, code-grounded audit note.
        """
        relevant_docs = self.retrieve(defect_description)
        context = "\n".join(f"- {d.page_content}" for d in relevant_docs)

        prompt = f"""You are a structural compliance auditor. Using ONLY the
code clauses given below, write a short (3-4 sentence) audit note for the
following defect. Cite the exact clause number(s). Do not invent clauses.

DEFECT: {defect_description}
MEASUREMENTS: {json.dumps(measurement)}

RELEVANT CODE CLAUSES:
{context}

AUDIT NOTE:"""

        response = ollama.chat(
            model=self.llm_model,
            messages=[{"role": "user", "content": prompt}],
        )
        return response["message"]["content"].strip()


if __name__ == "__main__":
    rag = ComplianceRAG()
    note = rag.generate_audit_note(
        defect_description="Structural crack on Column C3, ground floor",
        measurement={"max_width_mm": 0.42, "length_cm": 38.5},
    )
    print(note)
