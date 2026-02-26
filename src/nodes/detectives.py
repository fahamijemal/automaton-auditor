"""
Detective Layer — Forensic Sub-Agents.

These nodes ONLY collect facts; they never opine or score.
Each detective writes exclusively to its own key in state.evidences
(operator.ior reducer) — zero risk of parallel write collisions.

  RepoInvestigator → evidences["repo"]
  DocAnalyst       → evidences["doc"]
  VisionInspector  → evidences["vision"]

Gemini model: gemini-2.0-flash (fast, multimodal — see src/llm_config.py)
"""

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage

from src.llm_config import get_detective_llm
from src.state import AgentState, Evidence
from src.tools.git_tools import (
    clone_repo,
    extract_git_history,
    scan_file_tree,
    read_file_safe,
)
from src.tools.ast_tools import analyze_graph_structure, analyze_judges_file
from src.tools.pdf_tools import ingest_pdf, verify_concepts, extract_file_paths


# ── RepoInvestigator ──────────────────────────────────────────────────────────

def repo_investigator_node(state: AgentState) -> Dict[str, Any]:
    """
    Forensic Code Detective.

    Clones the repo into a sandboxed tempfile.TemporaryDirectory(),
    runs AST and git analysis, returns structured Evidence objects.
    Never uses os.system — all subprocess calls use capture_output + timeout.
    """
    repo_url = state["repo_url"]
    evidences: List[Evidence] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        repo_path = os.path.join(tmp_dir, "repo")

        # ── Clone (sandboxed) ──────────────────────────────────────────
        success, msg = clone_repo(repo_url, repo_path)
        if not success:
            evidences.append(Evidence(
                goal="Repository accessible and cloneable",
                found=False,
                location=repo_url,
                rationale=msg,
                confidence=1.0,
            ))
            return {
                "evidences": {"repo": evidences},
                "errors": [f"Clone failed: {msg}"],
            }

        # ── Forensic Protocol C: Git History ───────────────────────────
        git_data = extract_git_history(repo_path)
        commits  = git_data.get("commits", [])
        evidences.append(Evidence(
            goal="Git history: atomic progressive commits (>3, showing Environment→Tools→Graph)",
            found=git_data.get("atomic_progression", False),
            content=json.dumps(commits[:10], indent=2),
            location=f"{repo_url}/.git/log",
            rationale=(
                f"Commit count: {git_data.get('count', 0)}. "
                f"Monolithic: {git_data.get('is_monolithic', True)}. "
                f"Phase progression: {git_data.get('narrative_phases_detected', {})}"
            ),
            confidence=0.95,
        ))

        # ── Forensic Protocol A: State Management ─────────────────────
        file_tree    = scan_file_tree(repo_path)
        graph_analysis = analyze_graph_structure(repo_path)

        state_content = None
        for candidate in ["src/state.py", "src/graph.py"]:
            fp = os.path.join(repo_path, candidate)
            if os.path.exists(fp):
                state_content = read_file_safe(fp)
                break

        evidences.append(Evidence(
            goal="Pydantic BaseModel or TypedDict AgentState with Evidence and JudicialOpinion fields",
            found=graph_analysis.has_pydantic_state or graph_analysis.has_typed_dict_state,
            content=(state_content[:2000] if state_content else None),
            location="src/state.py or src/graph.py",
            rationale=(
                f"Pydantic BaseModel: {graph_analysis.has_pydantic_state}, "
                f"TypedDict: {graph_analysis.has_typed_dict_state}, "
                f"Annotated reducers: {graph_analysis.has_annotated_reducers}"
            ),
            confidence=0.9,
        ))

        # ── Forensic Protocol B: Graph Orchestration ──────────────────
        evidences.append(Evidence(
            goal="StateGraph with true parallel fan-out (Detectives) and fan-in (EvidenceAggregator)",
            found=graph_analysis.has_state_graph and graph_analysis.parallel_fan_out_detected,
            content=json.dumps({
                "nodes": graph_analysis.nodes,
                "edges": graph_analysis.edges[:25],
                "has_state_graph": graph_analysis.has_state_graph,
                "fan_out_detected": graph_analysis.parallel_fan_out_detected,
                "fan_in_detected": graph_analysis.parallel_fan_in_detected,
            }, indent=2),
            location="src/graph.py",
            rationale=(
                f"StateGraph found: {graph_analysis.has_state_graph}. "
                f"Fan-out: {graph_analysis.parallel_fan_out_detected}. "
                f"Fan-in: {graph_analysis.parallel_fan_in_detected}. "
                f"Detected nodes: {graph_analysis.nodes}"
            ),
            confidence=0.85,
        ))

        # ── Forensic Protocol: Safe Tool Engineering ──────────────────
        evidences.append(Evidence(
            goal="Git cloning sandboxed with tempfile.TemporaryDirectory() — no raw os.system calls",
            found=graph_analysis.tempfile_used and len(graph_analysis.security_issues) == 0,
            content="\n".join(graph_analysis.security_issues) if graph_analysis.security_issues else "No security issues found",
            location="src/tools/",
            rationale=(
                f"tempfile used: {graph_analysis.tempfile_used}. "
                f"Security issues detected: {graph_analysis.security_issues}"
            ),
            confidence=0.9,
        ))

        # ── Forensic Protocol: Structured Output Enforcement ──────────
        judges_path  = os.path.join(repo_path, "src", "nodes", "judges.py")
        judge_analysis = analyze_judges_file(judges_path)
        evidences.append(Evidence(
            goal="Judge nodes use .with_structured_output() bound to JudicialOpinion Pydantic schema",
            found=judge_analysis["structured_output_found"],
            content=json.dumps(judge_analysis, indent=2),
            location="src/nodes/judges.py",
            rationale=(
                f"File exists: {judge_analysis['file_exists']}. "
                f"Structured output: {judge_analysis['structured_output_found']}. "
                f"JudicialOpinion schema bound: {judge_analysis['pydantic_schema_bound']}. "
                f"Retry/error handling: {judge_analysis['retry_logic_found']}"
            ),
            confidence=0.9,
        ))

        # ── File inventory ────────────────────────────────────────────
        required = [
            "src/graph.py", "src/state.py",
            "src/nodes/detectives.py", "src/nodes/judges.py", "src/nodes/justice.py",
            "src/tools/git_tools.py", "src/tools/ast_tools.py",
            "rubric/week2_rubric.json", "README.md",
        ]
        missing  = [f for f in required if not file_tree.get(f)]
        evidences.append(Evidence(
            goal="All required source files exist in the repository",
            found=len(missing) == 0,
            content=json.dumps({
                "present": [f for f in required if file_tree.get(f)],
                "missing": missing,
            }, indent=2),
            location="Repository root",
            rationale=(f"Missing files: {missing}" if missing else "All required files present"),
            confidence=1.0,
        ))

    return {"evidences": {"repo": evidences}}


# ── DocAnalyst ────────────────────────────────────────────────────────────────

def doc_analyst_node(state: AgentState) -> Dict[str, Any]:
    """
    Forensic Paperwork Detective.

    Ingests the PDF report via RAG-lite chunking, verifies concept depth
    (Dialectical Synthesis, Fan-In/Fan-Out, Metacognition, State Synchronization),
    and extracts claimed file paths for later cross-referencing.
    """
    pdf_path = state.get("pdf_path", "")
    evidences: List[Evidence] = []

    if not pdf_path or not Path(pdf_path).exists():
        evidences.append(Evidence(
            goal="PDF report submitted and readable",
            found=False,
            location=pdf_path or "NOT PROVIDED",
            rationale="PDF path not provided or file does not exist",
            confidence=1.0,
        ))
        return {"evidences": {"doc": evidences}, "errors": ["No PDF provided"]}

    # ── Ingest PDF ────────────────────────────────────────────────────
    ingested = ingest_pdf(pdf_path)
    if not ingested["success"]:
        evidences.append(Evidence(
            goal="PDF report submitted and readable",
            found=False,
            location=pdf_path,
            rationale=ingested.get("error", "Unknown parse error"),
            confidence=1.0,
        ))
        return {
            "evidences": {"doc": evidences},
            "errors": [ingested.get("error", "PDF parse failed")],
        }

    evidences.append(Evidence(
        goal="PDF report submitted and readable",
        found=True,
        content=f"{ingested['word_count']} words, ~{ingested['page_count']} pages extracted",
        location=pdf_path,
        rationale="PDF successfully parsed via pdfplumber/pypdf",
        confidence=1.0,
    ))

    text = ingested["text"]

    # ── Forensic Protocol A: Concept Depth ───────────────────────────
    concepts = verify_concepts(text)
    for concept_key, concept_data in concepts.items():
        label   = concept_key.replace("_", " ").title()
        snippet = concept_data["occurrences"][0]["context"] if concept_data["occurrences"] else None
        evidences.append(Evidence(
            goal=f"Report demonstrates architectural understanding of {label} (not just buzzword)",
            found=concept_data["depth"] == "architectural",
            content=snippet,
            location=pdf_path,
            rationale=(
                f"Depth classification: {concept_data['depth']}. "
                f"Keyword occurrences: {len(concept_data['occurrences'])}. "
                f"Assessment: {'Deep explanation with implementation details' if concept_data['depth'] == 'architectural' else 'Surface mention or absent'}"
            ),
            confidence=0.8,
        ))

    # ── Forensic Protocol A: File Path Citation Check ─────────────────
    claimed_paths = extract_file_paths(text)
    evidences.append(Evidence(
        goal="File paths cited in report exist in repository (no hallucinated references)",
        found=len(claimed_paths) > 0,  # confidence boosted after cross-ref in Aggregator
        content=json.dumps({"claimed_paths": claimed_paths}, indent=2),
        location=pdf_path,
        rationale=(
            f"Extracted {len(claimed_paths)} file path references. "
            "Cross-reference with repo pending EvidenceAggregator fan-in."
        ),
        confidence=0.5,
    ))

    return {"evidences": {"doc": evidences}}


# ── VisionInspector ───────────────────────────────────────────────────────────

def vision_inspector_node(state: AgentState) -> Dict[str, Any]:
    """
    Forensic Diagram Detective.

    Extracts images from the PDF and analyses them with Gemini's multimodal
    vision to classify diagrams and verify the swarm architecture is depicted.

    Optional: gracefully degrades if no images are found.
    """
    pdf_path = state.get("pdf_path", "")
    evidences: List[Evidence] = []

    if not pdf_path or not Path(pdf_path).exists():
        evidences.append(Evidence(
            goal="Architecture diagram correctly depicts parallel swarm flow",
            found=False,
            location=pdf_path or "NOT PROVIDED",
            rationale="No PDF provided — cannot extract images",
            confidence=1.0,
        ))
        return {"evidences": {"vision": evidences}}

    from src.tools.pdf_tools import extract_images_from_pdf
    images = extract_images_from_pdf(pdf_path)

    if not images:
        evidences.append(Evidence(
            goal="Architecture diagram correctly depicts parallel swarm flow",
            found=False,
            location=pdf_path,
            rationale="No embedded images found in PDF — diagram may be absent or vector-only",
            confidence=0.7,
        ))
        return {"evidences": {"vision": evidences}}

    # Analyse with Gemini 2.0 Flash (multimodal)
    try:
        import base64
        llm = get_detective_llm()

        img_b64 = base64.b64encode(images[0]).decode()
        response = llm.invoke([
            SystemMessage(content=(
                "You are a forensic diagram analyst for a LangGraph multi-agent system. "
                "Analyse the architecture diagram and respond ONLY with a valid JSON object "
                "(no markdown, no explanation) with these exact keys:\n"
                '{"type": "StateGraph|SequenceDiagram|GenericFlowchart|Other", '
                '"has_parallel_detectives": true|false, '
                '"has_evidence_aggregation": true|false, '
                '"has_parallel_judges": true|false, '
                '"has_chief_justice": true|false, '
                '"description": "1-2 sentence structural summary"}'
            )),
            HumanMessage(content=[
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                },
                {
                    "type": "text",
                    "text": "Analyse this LangGraph architecture diagram forensically.",
                },
            ]),
        ])

        import re as _re
        json_text = _re.search(r"\{.*\}", response.content, _re.DOTALL)
        analysis  = json.loads(json_text.group()) if json_text else {}

        correct_flow = all([
            analysis.get("has_parallel_detectives"),
            analysis.get("has_evidence_aggregation"),
            analysis.get("has_parallel_judges"),
            analysis.get("has_chief_justice"),
        ])

        evidences.append(Evidence(
            goal="Architecture diagram correctly depicts parallel swarm flow",
            found=correct_flow,
            content=json.dumps(analysis, indent=2),
            location=f"{pdf_path} [image 1 of {len(images)}]",
            rationale=f"Gemini vision analysis: {analysis.get('description', 'N/A')}",
            confidence=0.85,
        ))

    except Exception as e:
        evidences.append(Evidence(
            goal="Architecture diagram correctly depicts parallel swarm flow",
            found=False,
            location=pdf_path,
            rationale=f"Vision analysis failed: {e}",
            confidence=0.3,
        ))

    return {"evidences": {"vision": evidences}}
