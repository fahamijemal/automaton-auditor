"""
PDF forensic tools for the DocAnalyst detective.
Implements RAG-lite chunking and concept verification.
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ── Attempt to import optional PDF libraries ─────────────────────────────────
try:
    import pdfplumber
    PDF_BACKEND = "pdfplumber"
except ImportError:
    pdfplumber = None

try:
    from pypdf import PdfReader
    PDF_BACKEND = "pypdf" if not pdfplumber else PDF_BACKEND
except ImportError:
    PdfReader = None

if not pdfplumber and not PdfReader:
    PDF_BACKEND = "none"


CONCEPT_KEYWORDS = {
    "dialectical_synthesis": [
        "dialectical synthesis", "dialectical", "thesis antithesis", "thesis-antithesis",
        "synthesis", "conflicting opinions", "judicial conflict",
    ],
    "fan_in_fan_out": [
        "fan-in", "fan-out", "fan in", "fan out", "parallel branch",
        "parallel execution", "concurrent", "synchronization node",
    ],
    "metacognition": [
        "metacognition", "meta-cognition", "thinking about thinking",
        "self-evaluation", "self evaluation", "reflective reasoning",
    ],
    "state_synchronization": [
        "state synchronization", "state sync", "reducer", "annotated reducer",
        "operator.add", "operator.ior", "state management",
    ],
}


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF, trying available backends."""
    p = Path(pdf_path)
    if not p.exists():
        return ""

    if pdfplumber:
        try:
            with pdfplumber.open(str(p)) as pdf:
                pages = [page.extract_text() or "" for page in pdf.pages]
            return "\n\n".join(pages)
        except Exception:
            pass

    if PdfReader:
        try:
            reader = PdfReader(str(p))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n\n".join(pages)
        except Exception:
            pass

    return ""


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    """Split text into overlapping chunks for RAG-lite retrieval."""
    if not text:
        return []
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks


def query_chunks(chunks: List[str], query: str, top_k: int = 3) -> List[str]:
    """
    Simple keyword-based retrieval over chunks.
    Returns the top_k chunks most relevant to the query.
    """
    query_words = set(query.lower().split())
    scored = []
    for chunk in chunks:
        chunk_words = set(chunk.lower().split())
        score = len(query_words & chunk_words)
        scored.append((score, chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k] if _ > 0]


def ingest_pdf(pdf_path: str) -> Dict[str, Any]:
    """
    Full PDF ingestion pipeline.
    Returns structured data with text, chunks, and initial concept detection.
    """
    text = extract_text_from_pdf(pdf_path)
    if not text:
        return {
            "success": False,
            "error": "Could not extract text — PDF may be image-only or missing",
            "text": "",
            "chunks": [],
            "word_count": 0,
        }

    chunks = chunk_text(text)
    return {
        "success": True,
        "text": text,
        "chunks": chunks,
        "word_count": len(text.split()),
        "page_count": text.count("\n\n"),
    }


def verify_concepts(text: str) -> Dict[str, Any]:
    """
    Forensic Protocol A: Detect deep concept usage vs buzzword dropping.
    Returns presence and context for each key concept.
    """
    text_lower = text.lower()
    results = {}

    for concept, keywords in CONCEPT_KEYWORDS.items():
        found_in = []
        for kw in keywords:
            idx = text_lower.find(kw)
            if idx != -1:
                # Extract surrounding context (200 chars)
                start = max(0, idx - 100)
                end = min(len(text), idx + len(kw) + 100)
                context = text[start:end].replace("\n", " ").strip()
                found_in.append({"keyword": kw, "context": context})

        results[concept] = {
            "found": len(found_in) > 0,
            "occurrences": found_in,
            "depth": "architectural" if len(found_in) >= 2 else ("surface" if found_in else "absent"),
        }

    return results


def extract_file_paths(text: str) -> List[str]:
    """
    Forensic Protocol A (Citation Check): Extract all file path references from text.
    Looks for patterns like src/nodes/judges.py or ./tools/ast_parser.py
    """
    # Match Unix-style paths with at least one slash and .py/.json/.md etc.
    pattern = r"(?:src|\.)?[/\\][\w/\\.\-]+\.\w{2,5}"
    matches = re.findall(pattern, text)
    # Deduplicate and clean
    cleaned = list({m.strip(".,;\"'()") for m in matches if len(m) > 4})
    return cleaned


def extract_images_from_pdf(pdf_path: str) -> List[bytes]:
    """
    VisionInspector: Extract embedded images from PDF for multimodal analysis.
    Returns list of raw image bytes.
    """
    images = []
    if not pdfplumber:
        return images

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                for img in page.images:
                    # pdfplumber provides image data dict
                    if "stream" in img:
                        images.append(img["stream"].get_data())
    except Exception:
        pass

    return images
