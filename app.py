import os
import pathlib
import json
from typing import Dict, Any, List

import orjson
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

BASE_DIR = pathlib.Path(__file__).parent
INDEX_DIR = BASE_DIR / "faiss_index"
DOCS_DIR = BASE_DIR / "documents"


SYSTEM_PROMPT = (
    "You are an insurance policy decision assistant.\n"
    "Strictly follow these output rules:\n"
    "- Respond with ONLY valid JSON that Python json.loads() can parse.\n"
    "- No text before or after the JSON. No markdown. No backticks.\n"
    "- Fields: decision (Approved|Rejected), amount (integer), justification (short, with clause refs).\n"
    "Tasks:\n"
    "1) Parse user query into age, procedure, location, policyDurationMonths.\n"
    "2) Read the provided policy clauses carefully.\n"
    "3) Decide Approved/Rejected. If Rejected, amount=0.\n"
    "4) Justify briefly with explicit clause references (e.g., Section 4.2).\n"
    "5) If unsure, Reject."
)

USER_PROMPT = (
    "Query: {query}\n\n"
    "Relevant Clauses (top {k}):\n{clauses}\n\n"
    "Return only JSON like:\n"
    "{{\n  \"decision\": \"Approved|Rejected\",\n  \"amount\": 0,\n  \"justification\": \"...\"\n}}"
)


def get_llm():
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        return ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return ChatOllama(model="llama3", temperature=0)


def load_or_create_index():
    if not INDEX_DIR.exists() or not any(INDEX_DIR.iterdir()):
        from ingest import build_faiss_index
        build_faiss_index()
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.load_local(str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True)


def retrieve_clauses(vs: FAISS, query: str, k: int = 5) -> List[Document]:
    return vs.similarity_search(query, k=k)


def format_clauses(docs: List[Document]) -> str:
    out = []
    for i, d in enumerate(docs, 1):
        meta = d.metadata or {}
        source = meta.get("source", "unknown")
        page = meta.get("page")
        page_str = f" (page {page})" if page is not None else ""
        out.append(f"[{i}] Source: {source}{page_str}\n{d.page_content.strip()}")
    return "\n\n".join(out)


def _extract_first_json_object(text: str) -> Dict[str, Any]:
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object start found")
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    candidate = text[start : i + 1]
                    try:
                        return json.loads(candidate)
                    except Exception:
                        try:
                            return orjson.loads(candidate)
                        except Exception:
                            pass
    raise ValueError("No complete JSON object found")


def call_llm(query: str, clauses: str, k: int) -> Dict[str, Any]:
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("user", USER_PROMPT)]
    )
    chain = prompt | get_llm() | StrOutputParser()
    raw = chain.invoke({"query": query, "clauses": clauses, "k": k})
    # Try strict parse
    try:
        return json.loads(raw)
    except Exception:
        pass
    try:
        return orjson.loads(raw)
    except Exception:
        pass
    # Attempt to extract first JSON object if extra text exists
    try:
        return _extract_first_json_object(raw)
    except Exception:
        return {"decision": "Rejected", "amount": 0, "justification": raw}


def run_query(query: str, k: int = 5) -> Dict[str, Any]:
    vs = load_or_create_index()
    docs = retrieve_clauses(vs, query, k=k)
    clauses = format_clauses(docs)
    result = call_llm(query, clauses, k)
    decision = result.get("decision") or "Rejected"
    amount = result.get("amount")
    try:
        amount_int = int(amount) if amount is not None else 0
    except Exception:
        amount_int = 0
    justification = result.get("justification") or "No justification provided."
    return {"decision": decision, "amount": amount_int, "justification": justification}


if __name__ == "__main__":
    # Sample query and expected output example
    sample_query = "46M, knee surgery, Pune, 3-month policy"
    # Expected sample output (example):
    # {
    #     "decision": "Approved",
    #     "amount": 250000,
    #     "justification": "Knee surgery is covered under section 4.2 of the policy for members under 50 years with more than 2-month coverage."
    # }

    result = run_query(sample_query, k=5)
    print(json.dumps(result, indent=2))
 