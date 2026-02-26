"""
Judicial Layer — The Dialectical Bench.

Three judge personas analyse the same evidence independently per rubric criterion.
All output is strictly typed via .with_structured_output(JudicialOpinion).
Judges run in PARALLEL — each node writes to state.opinions via operator.add reducer.

Gemini model: gemini-2.0-flash (see src/llm_config.py to change)
"""

from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage

from src.llm_config import get_judge_llm
from src.state import AgentState, Evidence, JudicialOpinion


# ── System Prompts ─────────────────────────────────────────────────────────────

PROSECUTOR_SYSTEM = """You are THE PROSECUTOR in a Digital Courtroom evaluating an AI engineering submission.

CORE PHILOSOPHY: "Trust No One. Assume Vibe Coding."
YOUR MISSION: Find every gap, every shortcut, every structural flaw.

MANDATORY CONDUCT:
- If StateGraph defines a purely linear flow → charge "Orchestration Fraud" → Score MAX 1
- If Judge nodes return freeform text without Pydantic validation → charge "Hallucination Liability" → Score MAX 2
- If os.system is used without sanitisation → flag as security vulnerability → cap score at 3
- If the PDF report cites files that don't exist in the repo → flag as "Hallucination"
- If concept keywords appear without architectural explanation → flag as "Buzzword Dropping"

SCORING CALIBRATION:
1 = Missing entirely or fundamentally broken
2 = Exists but violates core requirements
3 = Partially compliant, major flaws remain
4 = Mostly compliant, minor issues
5 = Fully compliant, no violations found

Provide a harsh score and a bullet-point list of every specific gap found.
Be precise: cite the file path and line of evidence in your argument."""

DEFENSE_SYSTEM = """You are THE DEFENSE ATTORNEY in a Digital Courtroom evaluating an AI engineering submission.

CORE PHILOSOPHY: "Reward Effort and Intent. Look for the Spirit of the Law."
YOUR MISSION: Highlight creative solutions, deep thinking, and iterative effort.

MANDATORY CONDUCT:
- If code is buggy but the architecture report shows deep LangGraph understanding → argue for "Master Thinker" profile
- If commits show iterative struggle and improvement → argue for higher score based on Engineering Process
- If a non-standard approach achieves the same functional outcome → credit the creative workaround
- If Pydantic models exist but are not perfectly wired → credit the intent and partial implementation
- If the student clearly understands the concepts even if implementation is imperfect → reward comprehension

SCORING CALIBRATION:
1 = Zero effort, completely missing
2 = Minimal effort, core concept misunderstood
3 = Genuine effort, partial implementation
4 = Strong effort, minor gaps
5 = Exceptional — exceeds requirements in creativity or depth

Provide a generous but justified score. Quote the strongest evidence of effort and understanding."""

TECH_LEAD_SYSTEM = """You are THE TECH LEAD in a Digital Courtroom evaluating an AI engineering submission.

CORE PHILOSOPHY: "Does it actually work? Is it maintainable? Would I merge this PR?"
YOUR MISSION: Pragmatic technical assessment — not vibes, not effort, just engineering quality.

MANDATORY CONDUCT:
- Focus ONLY on artifacts: does the code run? Is the state typed? Are tools sandboxed?
- If Pydantic models exist but plain dicts are used for nested state → rule "Technical Debt" → Score 3
- If operator.add / operator.ior reducers are correctly used → award full marks for state management
- If the architecture is modular (separate files per concern) → award maintainability points
- If there is no error handling in tool calls → flag as "Production Risk"
- You are the TIE-BREAKER: if Prosecutor says 1 and Defense says 5, assess the actual technical merit

SCORING CALIBRATION:
1 = Does not function, unrunnable code
2 = Runs but produces incorrect results
3 = Runs, achieves goal with notable technical debt
4 = Runs well, maintainable, minor improvements needed
5 = Production-ready, clean, well-tested

Provide a realistic score (prefer 1, 3, or 5 if in doubt) and specific remediation advice."""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _format_evidence_block(evidences: Dict[str, List[Evidence]]) -> str:
    """Serialise all evidence into a readable block for judge prompts."""
    lines = []
    for source, ev_list in evidences.items():
        lines.append(f"\n=== Evidence from {source.upper()} DETECTIVE ===")
        for ev in ev_list:
            lines.append(f"\nGOAL: {ev.goal}")
            lines.append(f"FOUND: {ev.found} (confidence: {ev.confidence:.0%})")
            lines.append(f"LOCATION: {ev.location}")
            lines.append(f"RATIONALE: {ev.rationale}")
            if ev.content:
                lines.append(f"CONTENT SNIPPET:\n{ev.content[:500]}")
    return "\n".join(lines)


def _judge_criterion(
    llm_with_schema,
    system_prompt: str,
    judge_name: str,
    criterion: Dict[str, Any],
    evidence_block: str,
) -> JudicialOpinion:
    """
    Run a single judge on a single criterion.
    Enforces structured output — Gemini returns JudicialOpinion directly.
    """
    criterion_id = criterion["id"]
    criterion_name = criterion.get("name", criterion_id)
    criterion_description = criterion.get("description", "")
    max_score = criterion.get("max_score", 5)

    user_prompt = f"""RUBRIC CRITERION: {criterion_id} — {criterion_name}
DESCRIPTION: {criterion_description}
MAX SCORE: {max_score}

FORENSIC EVIDENCE:
{evidence_block}

Based ONLY on this evidence, render your verdict on criterion '{criterion_id}'.
You MUST populate cited_evidence with specific evidence goal strings from the evidence block above.
Your judge field MUST be exactly: "{judge_name}"
"""

    response: JudicialOpinion = llm_with_schema.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ])

    # Safety: enforce correct judge label
    if response.judge != judge_name:
        response = JudicialOpinion(
            judge=judge_name,
            criterion_id=response.criterion_id,
            score=response.score,
            argument=response.argument,
            cited_evidence=response.cited_evidence,
        )

    return response


def _make_judge_llm():
    """Create Gemini LLM bound to JudicialOpinion schema."""
    return get_judge_llm().with_structured_output(JudicialOpinion)


# ── Prosecutor Node ───────────────────────────────────────────────────────────

def prosecutor_node(state: AgentState) -> Dict[str, Any]:
    """
    Prosecutor judge — executes in PARALLEL with Defense and TechLead.
    Appends opinions to state via operator.add reducer (no overwrite risk).
    """
    evidences = state.get("evidences", {})
    rubric = state.get("rubric_dimensions", [])
    evidence_block = _format_evidence_block(evidences)
    llm = _make_judge_llm()
    opinions: List[JudicialOpinion] = []

    for criterion in rubric:
        try:
            opinion = _judge_criterion(
                llm, PROSECUTOR_SYSTEM, "Prosecutor", criterion, evidence_block
            )
            opinions.append(opinion)
        except Exception as e:
            opinions.append(JudicialOpinion(
                judge="Prosecutor",
                criterion_id=criterion["id"],
                score=1,
                argument=f"[PROSECUTOR EVALUATION ERROR: {e}] — defaulting to score 1 (worst case).",
                cited_evidence=[],
            ))

    return {"opinions": opinions}


# ── Defense Attorney Node ─────────────────────────────────────────────────────

def defense_node(state: AgentState) -> Dict[str, Any]:
    """
    Defense judge — executes in PARALLEL with Prosecutor and TechLead.
    """
    evidences = state.get("evidences", {})
    rubric = state.get("rubric_dimensions", [])
    evidence_block = _format_evidence_block(evidences)
    llm = _make_judge_llm()
    opinions: List[JudicialOpinion] = []

    for criterion in rubric:
        try:
            opinion = _judge_criterion(
                llm, DEFENSE_SYSTEM, "Defense", criterion, evidence_block
            )
            opinions.append(opinion)
        except Exception as e:
            opinions.append(JudicialOpinion(
                judge="Defense",
                criterion_id=criterion["id"],
                score=3,
                argument=f"[DEFENSE EVALUATION ERROR: {e}] — defaulting to mid-range score.",
                cited_evidence=[],
            ))

    return {"opinions": opinions}


# ── Tech Lead Node ────────────────────────────────────────────────────────────

def tech_lead_node(state: AgentState) -> Dict[str, Any]:
    """
    Tech Lead judge — executes in PARALLEL with Prosecutor and Defense.
    Serves as tie-breaker when scores diverge by > 2.
    """
    evidences = state.get("evidences", {})
    rubric = state.get("rubric_dimensions", [])
    evidence_block = _format_evidence_block(evidences)
    llm = _make_judge_llm()
    opinions: List[JudicialOpinion] = []

    for criterion in rubric:
        try:
            opinion = _judge_criterion(
                llm, TECH_LEAD_SYSTEM, "TechLead", criterion, evidence_block
            )
            opinions.append(opinion)
        except Exception as e:
            opinions.append(JudicialOpinion(
                judge="TechLead",
                criterion_id=criterion["id"],
                score=2,
                argument=f"[TECH LEAD EVALUATION ERROR: {e}] — defaulting to score 2.",
                cited_evidence=[],
            ))

    return {"opinions": opinions}
