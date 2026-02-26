"""
Document analysis tools for the DocAnalyst agent.
Implements RAG-lite chunked PDF parsing and cross-reference checking.
Uses pymupdf (fitz) for PDF parsing with optional docling support.
"""

import io
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PDF / Markdown ingestion
# ---------------------------------------------------------------------------

CONCEPT_KEYWORDS = [
    "dialectical synthesis",
    "fan-in",
    "fan-out",
    "fan in",
    "fan out",
    "metacognition",
    "state synchronization",
    "state reducer",
    "parallel orchestration",
    "hierarchical",
    "stategraph",
    "langgraph",
    "constitutional ai",
]


def ingest_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Parse a PDF into semantic chunks for RAG-lite retrieval.
    Returns list of {page, chunk_index, text} dicts.
    Falls back to plain text extraction if advanced parser unavailable.
    """
    chunks: List[Dict[str, Any]] = []

    try:
        import fitz  # pymupdf

        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            # Split into ~300-word chunks
            words = text.split()
            chunk_size = 300
            for i in range(0, len(words), chunk_size):
                chunk_text = " ".join(words[i : i + chunk_size])
                if chunk_text.strip():
                    chunks.append(
                        {
                            "page": page_num + 1,
                            "chunk_index": i // chunk_size,
                            "text": chunk_text,
                        }
                    )
        doc.close()
    except ImportError:
        logger.warning("pymupdf not available, attempting pdfplumber")
        try:
            import pdfplumber

            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    text = page.extract_text() or ""
                    words = text.split()
                    chunk_size = 300
                    for i in range(0, len(words), chunk_size):
                        chunk_text = " ".join(words[i : i + chunk_size])
                        if chunk_text.strip():
                            chunks.append(
                                {
                                    "page": page_num + 1,
                                    "chunk_index": i // chunk_size,
                                    "text": chunk_text,
                                }
                            )
        except Exception as e:
            logger.error("PDF parsing failed: %s", e)

    return chunks


def query_chunks(
    chunks: List[Dict[str, Any]], query: str, top_k: int = 5
) -> List[Dict[str, Any]]:
    """
    Simple BM25-lite keyword relevance search over chunks.
    Returns top_k most relevant chunks for a given query.
    """
    query_terms = set(query.lower().split())
    scored = []
    for chunk in chunks:
        text_lower = chunk["text"].lower()
        score = sum(1 for term in query_terms if term in text_lower)
        if score > 0:
            scored.append((score, chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]


def extract_file_paths_from_text(text: str) -> List[str]:
    """
    Extract file path references from text using regex.
    Matches patterns like src/nodes/judges.py, ./tools/ast_parser.py, etc.
    """
    pattern = r"(?:src|\.)/[\w/\-\.]+\.(?:py|json|md|txt|yaml|yml|toml)"
    raw = re.findall(pattern, text)
    # Also match bare relative paths
    pattern2 = r"\b[\w]+/[\w/\-\.]+\.(?:py|json|md|txt|yaml|yml|toml)\b"
    raw += re.findall(pattern2, text)
    # Deduplicate while preserving order
    seen = set()
    result = []
    for p in raw:
        if p not in seen:
            seen.add(p)
            result.append(p)
    return result


def scan_for_concepts(
    chunks: List[Dict[str, Any]]
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Scan all chunks for deep concept usage.
    Returns dict mapping concept -> list of {page, excerpt} where it appears.
    """
    findings: Dict[str, List[Dict[str, Any]]] = {k: [] for k in CONCEPT_KEYWORDS}

    for chunk in chunks:
        text_lower = chunk["text"].lower()
        for concept in CONCEPT_KEYWORDS:
            if concept in text_lower:
                # Find surrounding sentence
                idx = text_lower.find(concept)
                start = max(0, idx - 100)
                end = min(len(chunk["text"]), idx + 200)
                excerpt = chunk["text"][start:end]
                findings[concept].append(
                    {"page": chunk["page"], "excerpt": excerpt.strip()}
                )

    return findings


def assess_concept_depth(findings: Dict[str, List[Dict[str, Any]]]) -> Dict[str, str]:
    """
    Evaluate whether concepts are used as buzzwords or with architectural depth.
    Returns dict mapping concept -> "deep" | "superficial" | "absent".
    """
    depth_indicators = [
        "because",
        "therefore",
        "implemented",
        "enables",
        "prevents",
        "by using",
        "through",
        "via",
        "which allows",
        "so that",
        "ensures",
        "architecture",
        "design",
        "pattern",
    ]

    assessment = {}
    for concept, occurrences in findings.items():
        if not occurrences:
            assessment[concept] = "absent"
            continue

        # Check if any occurrence contains explanatory language
        has_depth = False
        for occ in occurrences:
            excerpt_lower = occ["excerpt"].lower()
            if any(ind in excerpt_lower for ind in depth_indicators):
                has_depth = True
                break
        assessment[concept] = "deep" if has_depth else "superficial"

    return assessment


def extract_images_from_pdf(pdf_path: str) -> List[bytes]:
    """
    Extract embedded images from a PDF for VisionInspector.
    Returns list of image bytes (PNG/JPEG).
    """
    images = []
    try:
        import fitz

        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            page = doc[page_num]
            image_list = page.get_images(full=True)
            for img_index, img in enumerate(image_list):
                xref = img[0]
                base_image = doc.extract_image(xref)
                images.append(base_image["image"])
        doc.close()
    except ImportError:
        logger.warning("pymupdf not available — image extraction skipped")
    except Exception as e:
        logger.error("Image extraction error: %s", e)

    return images


def read_markdown(md_path: str) -> str:
    """Read a Markdown file and return its content."""
    try:
        with open(md_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.error("Could not read markdown %s: %s", md_path, e)
        return ""
