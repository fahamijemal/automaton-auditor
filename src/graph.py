"""
The LangGraph StateGraph definition — The Digital Courtroom.

Architecture:
  START
    └── [PARALLEL FAN-OUT]
          ├── RepoInvestigator
          ├── DocAnalyst
          └── VisionInspector
                ↓ [FAN-IN]
          EvidenceAggregator
                ↓
          [PARALLEL FAN-OUT]
          ├── Prosecutor
          ├── Defense
          └── TechLead
                ↓ [FAN-IN]
          ChiefJustice
                ↓
          ReportGenerator
                ↓
             END
"""

from langgraph.graph import StateGraph, START, END

from src.state import AgentState
from src.nodes.detectives import (
    repo_investigator_node,
    doc_analyst_node,
    vision_inspector_node,
)
from src.nodes.judges import prosecutor_node, defense_node, tech_lead_node
from src.nodes.justice import (
    evidence_aggregator_node,
    chief_justice_node,
    report_generator_node,
)


def build_graph() -> StateGraph:
    """
    Construct and compile the Digital Courtroom StateGraph.

    Parallel Fan-Out is achieved by connecting START to all three
    Detective nodes simultaneously. LangGraph executes sibling nodes
    concurrently when they share the same source.

    Fan-In is achieved by connecting all three Detectives to the
    EvidenceAggregator node, which acts as a synchronisation barrier.
    """
    builder = StateGraph(AgentState)

    # ── Layer 1: Detective Nodes ──────────────────────────────────────
    builder.add_node("RepoInvestigator", repo_investigator_node)
    builder.add_node("DocAnalyst", doc_analyst_node)
    builder.add_node("VisionInspector", vision_inspector_node)

    # ── Synchronisation (Fan-In after Detectives) ─────────────────────
    builder.add_node("EvidenceAggregator", evidence_aggregator_node)

    # ── Layer 2: Judicial Nodes ───────────────────────────────────────
    builder.add_node("Prosecutor", prosecutor_node)
    builder.add_node("Defense", defense_node)
    builder.add_node("TechLead", tech_lead_node)

    # ── Layer 3: Supreme Court ────────────────────────────────────────
    builder.add_node("ChiefJustice", chief_justice_node)
    builder.add_node("ReportGenerator", report_generator_node)

    # ── Wiring: Fan-Out from START → All Detectives (parallel) ────────
    builder.add_edge(START, "RepoInvestigator")
    builder.add_edge(START, "DocAnalyst")
    builder.add_edge(START, "VisionInspector")

    # ── Wiring: Fan-In — All Detectives → EvidenceAggregator ──────────
    builder.add_edge("RepoInvestigator", "EvidenceAggregator")
    builder.add_edge("DocAnalyst", "EvidenceAggregator")
    builder.add_edge("VisionInspector", "EvidenceAggregator")

    # ── Wiring: Fan-Out — EvidenceAggregator → All Judges (parallel) ──
    builder.add_edge("EvidenceAggregator", "Prosecutor")
    builder.add_edge("EvidenceAggregator", "Defense")
    builder.add_edge("EvidenceAggregator", "TechLead")

    # ── Wiring: Fan-In — All Judges → ChiefJustice ────────────────────
    builder.add_edge("Prosecutor", "ChiefJustice")
    builder.add_edge("Defense", "ChiefJustice")
    builder.add_edge("TechLead", "ChiefJustice")

    # ── Wiring: Supreme Court → Report ───────────────────────────────
    builder.add_edge("ChiefJustice", "ReportGenerator")
    builder.add_edge("ReportGenerator", END)

    return builder.compile()


# Singleton compiled graph
graph = build_graph()
