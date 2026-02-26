"""
Supreme Court Layer — The Chief Justice and Report Generator.

Synthesises conflicting judicial opinions into a final binding verdict.
Applies hardcoded deterministic rules BEFORE LLM synthesis to prevent
the model from overriding security/evidence rules via persuasion.

Gemini model: gemini-2.5-pro (highest reasoning, see src/llm_config.py)
"""

import json
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from src.llm_config import get_justice_llm
from src.state import AgentState, Evidence, FinalVerdict, JudicialOpinion


# ── Hardcoded Conflict Resolution Rules ──────────────────────────────────────

def apply_deterministic_rules(
    criterion_id: str,
    prosecutor_score: int,
    defense_score: int,
    tech_lead_score: int,
    prosecutor_arg: str,
    evidence_map: Dict[str, List[Evidence]],
) -> Tuple[Optional[int], List[str]]:
    """
    Apply hardcoded rules BEFORE LLM synthesis.
    Returns (forced_score_or_None, list_of_applied_rules).

    Rule of Security    — confirmed vulnerability caps score at 3
    Rule of Evidence    — Defense overruled if repo contradicts its claim
    Rule of High Variance — spread > 2 defers to Tech Lead
    Rule of Functionality — Tech Lead confirmation carries highest weight on arch criteria
    """
    applied_rules: List[str] = []
    forced_score: Optional[int] = None

    all_evidence: List[Evidence] = []
    for ev_list in evidence_map.values():
        all_evidence.extend(ev_list)

    # ── Rule of Security ─────────────────────────────────────────────────────
    security_evidence = [
        e for e in all_evidence
        if any(kw in e.goal.lower() for kw in ("security", "sandbox", "os.system", "tempfile"))
    ]
    has_security_violation = any(
        (not e.found and e.confidence >= 0.8) for e in security_evidence
    )
    if has_security_violation and any(
        kw in criterion_id for kw in ("safe", "tool", "security", "engineering")
    ):
        if max(defense_score, tech_lead_score) > 3:
            forced_score = 3
            applied_rules.append(
                "⚖️ Rule of Security: Confirmed security vulnerability (missing tempfile sandbox "
                "or raw os.system call). Score CAPPED at 3 — Defense effort argument overridden."
            )

    # ── Rule of Evidence ─────────────────────────────────────────────────────
    if defense_score - prosecutor_score >= 2:
        contradicting = [
            e for e in all_evidence
            if not e.found and e.confidence >= 0.85
            and criterion_id.replace("_", " ") in e.goal.lower()
        ]
        if contradicting:
            resolved = max(prosecutor_score, (prosecutor_score + tech_lead_score) // 2)
            if forced_score is None:
                forced_score = resolved
            applied_rules.append(
                f"⚖️ Rule of Evidence: Defense score ({defense_score}) exceeds Prosecutor ({prosecutor_score}) "
                f"by 2+ points but repo evidence contradicts Defense claim. "
                f"Defense OVERRULED. Score set to Prosecutor/TechLead midpoint: {resolved}."
            )

    # ── Rule of High Variance ────────────────────────────────────────────────
    scores = [prosecutor_score, defense_score, tech_lead_score]
    variance = max(scores) - min(scores)
    if variance > 2 and forced_score is None:
        forced_score = tech_lead_score
        applied_rules.append(
            f"⚖️ Rule of High Variance: Score spread = {variance} "
            f"(Prosecutor: {prosecutor_score}, Defense: {defense_score}, TechLead: {tech_lead_score}). "
            f"Tech Lead score ({tech_lead_score}) applied as tie-breaker."
        )

    # ── Rule of Functionality ────────────────────────────────────────────────
    arch_criteria = {"langgraph_architecture", "graph_orchestration", "state_management"}
    if criterion_id in arch_criteria and tech_lead_score >= 4 and forced_score is None:
        forced_score = tech_lead_score
        applied_rules.append(
            f"⚖️ Rule of Functionality: Tech Lead confirmed architecture is modular and workable "
            f"(score {tech_lead_score}). Highest weight applied to Tech Lead on architecture criterion."
        )

    return forced_score, applied_rules


# ── Evidence Aggregator ───────────────────────────────────────────────────────

def evidence_aggregator_node(state: AgentState) -> Dict[str, Any]:
    """
    Fan-In synchronisation node — waits for ALL three detectives to complete.

    Responsibilities:
    1. Cross-reference file paths claimed in PDF vs actual repo contents
    2. Build an aggregated evidence summary for the judges
    3. Update doc evidence with verified/hallucinated path classification
    """
    evidences = state.get("evidences", {})

    # ── Cross-reference claimed PDF paths vs repo file inventory ─────────────
    doc_evidences: List[Evidence] = list(evidences.get("doc", []))
    repo_evidences: List[Evidence] = evidences.get("repo", [])

    claimed_paths_ev = next(
        (e for e in doc_evidences if "File paths cited" in e.goal), None
    )
    file_inventory_ev = next(
        (e for e in repo_evidences if "required source files" in e.goal), None
    )

    if claimed_paths_ev and claimed_paths_ev.content and file_inventory_ev and file_inventory_ev.content:
        try:
            claimed = json.loads(claimed_paths_ev.content).get("claimed_paths", [])
            inventory = json.loads(file_inventory_ev.content)
            present_files = inventory.get("present", [])

            verified = [p for p in claimed if any(
                p.endswith(f.split("/")[-1]) or f.endswith(p.lstrip("./"))
                for f in present_files
            )]
            hallucinated = [p for p in claimed if p not in verified]

            updated_ev = Evidence(
                goal=claimed_paths_ev.goal,
                found=len(hallucinated) == 0 and len(claimed) > 0,
                content=json.dumps({"verified": verified, "hallucinated": hallucinated}, indent=2),
                location=claimed_paths_ev.location,
                rationale=(
                    f"Cross-referenced with repo. "
                    f"Verified: {len(verified)}, Hallucinated: {len(hallucinated)}"
                ),
                confidence=0.95,
            )
            doc_evidences = [
                updated_ev if e.goal == claimed_paths_ev.goal else e
                for e in doc_evidences
            ]
            evidences = {**evidences, "doc": doc_evidences}
        except Exception:
            pass

    # ── Build aggregated summary for judge prompts ────────────────────────────
    all_evidence: List[Evidence] = []
    for ev_list in evidences.values():
        all_evidence.extend(ev_list)

    critical_failures = [
        {"goal": e.goal, "confidence": e.confidence, "rationale": e.rationale}
        for e in all_evidence
        if not e.found and e.confidence >= 0.8
    ]

    aggregated = {
        "total_evidence_items": len(all_evidence),
        "evidence_by_source": {k: len(v) for k, v in evidences.items()},
        "critical_failures": critical_failures,
        "passed_checks": sum(1 for e in all_evidence if e.found),
        "failed_checks": sum(1 for e in all_evidence if not e.found),
    }

    return {"evidences": evidences, "aggregated_evidence": aggregated}


# ── Chief Justice ─────────────────────────────────────────────────────────────

CHIEF_JUSTICE_SYSTEM = """You are THE CHIEF JUSTICE of the Digital Courtroom.

You receive the conflicting opinions of the Prosecutor, Defense Attorney, and Tech Lead
for a specific rubric criterion. Your role is SYNTHESIS — not averaging.

You MUST:
1. Acknowledge the strongest argument from each judge
2. Note which deterministic rules have already been applied (if any)
3. Honour forced scores — if a rule has forced a score, your final_score MUST match it
4. Write a clear dissent_summary explaining the judicial conflict and your resolution
5. Provide SPECIFIC, file-level remediation instructions (name the exact file to edit)

Your output is a FinalVerdict JSON object. Be precise. Be just. Be actionable."""


def chief_justice_node(state: AgentState) -> Dict[str, Any]:
    """
    The Supreme Court synthesis engine.

    For each rubric criterion:
    1. Apply deterministic rules (may force a score)
    2. Send all three judicial opinions + forced score to Gemini 2.5 Pro
    3. Collect FinalVerdict with dissent summary and remediation plan
    """
    opinions: List[JudicialOpinion] = state.get("opinions", [])
    evidences = state.get("evidences", {})
    rubric = state.get("rubric_dimensions", [])

    # Group opinions by criterion_id
    by_criterion: Dict[str, Dict[str, JudicialOpinion]] = defaultdict(dict)
    for op in opinions:
        by_criterion[op.criterion_id][op.judge] = op

    llm = get_justice_llm().with_structured_output(FinalVerdict)
    verdicts: List[FinalVerdict] = []

    for criterion in rubric:
        cid = criterion["id"]
        ops = by_criterion.get(cid, {})

        p_op = ops.get("Prosecutor")
        d_op = ops.get("Defense")
        t_op = ops.get("TechLead")

        p_score = p_op.score if p_op else 1
        d_score = d_op.score if d_op else 3
        t_score = t_op.score if t_op else 2
        p_arg   = p_op.argument if p_op else ""

        # Apply deterministic rules FIRST
        forced_score, applied_rules = apply_deterministic_rules(
            cid, p_score, d_score, t_score, p_arg, evidences
        )

        # Compose synthesis prompt
        opinions_block = "\n\n".join([
            f"PROSECUTOR (score {p_score}/5):\n{p_arg}" if p_op else "PROSECUTOR: No opinion submitted",
            f"DEFENSE (score {d_score}/5):\n{d_op.argument}" if d_op else "DEFENSE: No opinion submitted",
            f"TECH LEAD (score {t_score}/5):\n{t_op.argument}" if t_op else "TECH LEAD: No opinion submitted",
        ])

        forced_note = (
            f"\n\n🔒 DETERMINISTIC RULES APPLIED — final_score MUST be {forced_score}:\n"
            + "\n".join(f"  - {r}" for r in applied_rules)
            if forced_score is not None else ""
        )

        user_prompt = f"""CRITERION: {cid} — {criterion.get('name', '')}
DESCRIPTION: {criterion.get('description', '')}

JUDICIAL OPINIONS:
{opinions_block}
{forced_note}

Synthesise a FinalVerdict. Your criterion_id must be exactly: "{cid}"
"""

        try:
            verdict: FinalVerdict = llm.invoke([
                SystemMessage(content=CHIEF_JUSTICE_SYSTEM),
                HumanMessage(content=user_prompt),
            ])

            # Enforce forced score — Gemini cannot override deterministic rules
            if forced_score is not None and verdict.final_score != forced_score:
                verdict = FinalVerdict(
                    criterion_id=cid,
                    final_score=forced_score,
                    dissent_summary=verdict.dissent_summary,
                    remediation=verdict.remediation,
                    applied_rules=applied_rules + (verdict.applied_rules or []),
                )

        except Exception as e:
            verdict = FinalVerdict(
                criterion_id=cid,
                final_score=forced_score if forced_score is not None else 2,
                dissent_summary=f"Chief Justice synthesis failed: {e}. Manual review required.",
                remediation=f"Review criterion '{cid}' manually — automated synthesis unavailable.",
                applied_rules=applied_rules,
            )

        verdicts.append(verdict)

    return {"verdicts": verdicts}


# ── Report Generator ──────────────────────────────────────────────────────────

def report_generator_node(state: AgentState) -> Dict[str, Any]:
    """
    Generates the final structured Markdown Audit Report.

    Structure:
      1. Header & Metadata
      2. Executive Summary (grade, strengths, critical failures)
      3. Scorecard Table
      4. Criterion-by-Criterion Breakdown (dissent + judicial arguments)
      5. Remediation Plan (only for failing criteria)
      6. Audit Errors (if any)
    """
    verdicts: List[FinalVerdict]    = state.get("verdicts", [])
    repo_url: str                   = state.get("repo_url", "UNKNOWN")
    rubric: List[Dict]              = state.get("rubric_dimensions", [])
    opinions: List[JudicialOpinion] = state.get("opinions", [])
    errors: List[str]               = state.get("errors", [])

    now          = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    total_score  = sum(v.final_score for v in verdicts)
    max_score    = len(rubric) * 5
    pct          = int(100 * total_score / max_score) if max_score else 0

    # Grade bands
    if pct >= 85:   grade = "A — Distinguished Architect"
    elif pct >= 70: grade = "B — Competent Engineer"
    elif pct >= 55: grade = "C — Developing Practitioner"
    elif pct >= 40: grade = "D — Foundational Understanding Only"
    else:           grade = "F — Insufficient Evidence of Competency"

    # Index opinions by criterion
    opinion_idx: Dict[str, Dict[str, JudicialOpinion]] = defaultdict(dict)
    for op in opinions:
        opinion_idx[op.criterion_id][op.judge] = op

    lines: List[str] = []

    # ── Header ────────────────────────────────────────────────────────────────
    lines += [
        "# 🏛️ Automaton Auditor — Forensic Audit Report",
        "",
        f"| Field | Value |",
        f"|-------|-------|",
        f"| **Repository** | `{repo_url}` |",
        f"| **Audit Timestamp** | {now} |",
        f"| **Overall Score** | {total_score} / {max_score} ({pct}%) |",
        f"| **Grade** | {grade} |",
        f"| **LLM Stack** | Detectives: gemini-2.0-flash · Judges: gemini-2.0-flash · Justice: gemini-2.5-pro |",
        "",
        "---",
        "",
    ]

    # ── Executive Summary ─────────────────────────────────────────────────────
    passing  = [v for v in verdicts if v.final_score >= 4]
    failing  = [v for v in verdicts if v.final_score <= 2]
    mid      = [v for v in verdicts if v.final_score == 3]

    lines += ["## 📋 Executive Summary", ""]
    if passing:
        lines.append(
            f"✅ **Strengths** ({len(passing)} criteria scoring 4–5): "
            + ", ".join(f"`{v.criterion_id}`" for v in passing)
        )
    if mid:
        lines.append(
            f"⚠️  **Needs Improvement** ({len(mid)} criteria scoring 3): "
            + ", ".join(f"`{v.criterion_id}`" for v in mid)
        )
    if failing:
        lines.append(
            f"❌ **Critical Failures** ({len(failing)} criteria scoring 1–2): "
            + ", ".join(f"`{v.criterion_id}`" for v in failing)
        )

    lines += ["", "---", ""]

    # ── Scorecard Table ───────────────────────────────────────────────────────
    lines += [
        "## 📊 Scorecard",
        "",
        "| Criterion | ⚔️ Prosecutor | 🛡️ Defense | 🔧 Tech Lead | **Final** | Bar |",
        "|-----------|:---:|:---:|:---:|:---:|-----|",
    ]
    for v in verdicts:
        ops = opinion_idx.get(v.criterion_id, {})
        p = ops.get("Prosecutor")
        d = ops.get("Defense")
        t = ops.get("TechLead")
        bar = "█" * v.final_score + "░" * (5 - v.final_score)
        lines.append(
            f"| `{v.criterion_id}` "
            f"| {p.score if p else '—'} "
            f"| {d.score if d else '—'} "
            f"| {t.score if t else '—'} "
            f"| **{v.final_score}** "
            f"| `{bar}` |"
        )
    lines += [
        f"| **TOTAL** | | | | **{total_score}/{max_score}** | |",
        "",
        "---",
        "",
    ]

    # ── Criterion Breakdown ───────────────────────────────────────────────────
    lines += ["## ⚖️ Criterion-by-Criterion Breakdown", ""]
    for v in verdicts:
        ops = opinion_idx.get(v.criterion_id, {})
        score_emoji = "✅" if v.final_score >= 4 else ("⚠️" if v.final_score == 3 else "❌")

        lines += [
            f"### {score_emoji} `{v.criterion_id}` — {v.final_score}/5",
            "",
            f"**Dissent & Resolution:**",
            v.dissent_summary,
            "",
        ]

        if ops:
            lines.append("**Judicial Arguments:**")
            for judge_name, icon in [("Prosecutor", "⚔️"), ("Defense", "🛡️"), ("TechLead", "🔧")]:
                op = ops.get(judge_name)
                if op:
                    preview = op.argument[:300].replace("\n", " ")
                    lines.append(f"> {icon} **{judge_name}** (score {op.score}/5): {preview}…")
            lines.append("")

        if v.applied_rules:
            lines.append("**Rules Applied:**")
            for rule in v.applied_rules:
                lines.append(f"- {rule}")
            lines.append("")

        lines.append("---")
        lines.append("")

    # ── Remediation Plan ──────────────────────────────────────────────────────
    lines += ["## 🛠️ Remediation Plan", ""]
    needs_fix = [v for v in verdicts if v.final_score < 4]
    if needs_fix:
        for v in needs_fix:
            lines += [
                f"### Fix `{v.criterion_id}` (current score: {v.final_score}/5)",
                "",
                v.remediation,
                "",
            ]
    else:
        lines.append("🎉 No critical remediations required — all criteria scored 4+.")
        lines.append("")

    # ── Errors ────────────────────────────────────────────────────────────────
    if errors:
        lines += ["## ⚠️ Audit Errors", ""]
        for err in errors:
            lines.append(f"- `{err}`")
        lines.append("")

    lines += [
        "---",
        "",
        "*Generated by **Automaton Auditor** — FDE Week 2 Digital Courtroom*  ",
        f"*Gemini Stack: `gemini-2.0-flash` (Detectives + Judges) · `gemini-2.5-pro` (Chief Justice)*",
    ]

    return {"final_report": "\n".join(lines)}
