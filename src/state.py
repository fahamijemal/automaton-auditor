"""
State definitions for the Automaton Auditor.
Uses Pydantic BaseModel and TypedDict with annotated reducers
to safely handle parallel agent writes.
"""

import operator
from typing import Annotated, Dict, List, Literal, Optional, Any
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class Evidence(BaseModel):
    """Structured forensic evidence collected by Detective agents."""
    goal: str = Field(description="What this evidence was collected to prove or disprove")
    found: bool = Field(description="Whether the artifact exists")
    content: Optional[str] = Field(default=None, description="Relevant content snippet")
    location: str = Field(description="File path or commit hash where evidence was found")
    rationale: str = Field(description="Rationale for confidence in this evidence")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score 0-1")


class JudicialOpinion(BaseModel):
    """Structured opinion from a Judge agent on a specific rubric criterion."""
    judge: Literal["Prosecutor", "Defense", "TechLead"]
    criterion_id: str = Field(description="The rubric criterion being evaluated")
    score: int = Field(ge=1, le=5, description="Score 1-5 for this criterion")
    argument: str = Field(description="The judge's full argument")
    cited_evidence: List[str] = Field(
        description="List of evidence goal strings cited in this opinion"
    )


class FinalVerdict(BaseModel):
    """The Chief Justice's final ruling on a single criterion."""
    criterion_id: str
    final_score: int = Field(ge=1, le=5)
    dissent_summary: str = Field(description="Summary of judicial conflict and resolution")
    remediation: str = Field(description="Specific file-level remediation instructions")
    applied_rules: List[str] = Field(description="Which hardcoded rules were applied")


class AgentState(TypedDict):
    """
    Central state for the LangGraph orchestration.

    Uses Annotated reducers to prevent parallel agent writes from
    overwriting each other:
    - evidences: operator.ior merges dicts (each detective writes its own key)
    - opinions: operator.add concatenates lists (each judge appends its opinion)
    """
    repo_url: str
    pdf_path: str
    rubric_dimensions: List[Dict[str, Any]]

    # Reducer: dict merge — each detective writes under its own key
    evidences: Annotated[Dict[str, List[Evidence]], operator.ior]

    # Reducer: list concat — each judge appends its JudicialOpinion
    opinions: Annotated[List[JudicialOpinion], operator.add]

    # Intermediate aggregated evidence (set by EvidenceAggregator node)
    aggregated_evidence: Optional[Dict[str, Any]]

    # Final verdicts per criterion (set by ChiefJustice)
    verdicts: Optional[List[FinalVerdict]]

    # Final markdown report (set by ReportGenerator)
    final_report: str

    # Error tracking
    errors: Annotated[List[str], operator.add]
