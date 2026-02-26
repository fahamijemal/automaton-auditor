# 🏛️ Automaton Auditor — The Digital Courtroom

> **FDE Challenge Week 2**: Orchestrating Deep LangGraph Swarms for Autonomous Governance

A production-grade hierarchical multi-agent system that audits AI engineering submissions
using a **dialectical judicial process** — three Gemini-powered judge personas argue in
parallel, a Chief Justice synthesises with hardcoded rules, and a structured Markdown
verdict is rendered automatically.

---

## Gemini Model Stack

| Layer | Node | Model | Reason |
|-------|------|-------|--------|
| Detective | RepoInvestigator, DocAnalyst | — | Pure Python (no LLM needed) |
| Detective | VisionInspector | `gemini-2.0-flash` | Multimodal image analysis |
| Judicial | Prosecutor, Defense, TechLead | `gemini-2.0-flash` | Fast structured output (3× parallel) |
| Supreme Court | ChiefJustice | `gemini-2.5-pro` | Deepest reasoning for synthesis |

Model versions are configured in **one place**: `src/llm_config.py`

---

## Architecture

```
                    START
                      │
     ┌────────────────┼────────────────┐
     ▼                ▼                ▼
RepoInvestigator  DocAnalyst    VisionInspector
(AST + Git)    (PDF RAG-lite)  (gemini-2.0-flash)
     │                │                │
     └────────────────┼────────────────┘
                      ▼
              EvidenceAggregator
          (Fan-In · Cross-Reference)
                      │
     ┌────────────────┼────────────────┐
     ▼                ▼                ▼
  Prosecutor       Defense          TechLead
  (Critical)     (Optimistic)     (Pragmatic)
  gemini-2.0-flash × 3 — .with_structured_output(JudicialOpinion)
     │                │                │
     └────────────────┼────────────────┘
                      ▼
                ChiefJustice
           (gemini-2.5-pro · 4 Hardcoded Rules)
                      │
               ReportGenerator
                      │
               Markdown Report
```

---

## Quick Start

### 1. Clone & setup

```bash
git clone https://github.com/fahamijemal/automaton-auditor
cd automaton-auditor

# Using uv (recommended)
uv venv .venv && source .venv/bin/activate
uv pip install -e .

# Or pip
pip install -e .
```

### 2. Configure

```bash
cp .env.example .env
# Add your GOOGLE_API_KEY (https://aistudio.google.com/app/apikey)
# Add LANGCHAIN_API_KEY for LangSmith traces (optional but recommended)
```

### 3. Run an audit

```bash
# Audit a peer's repo + PDF report
python main.py \
  --repo https://github.com/peer/their-week2-repo \
  --pdf their_report.pdf \
  --output-dir audit/report_onpeer_generated

# Audit your own repo (self-audit)
python main.py \
  --repo https://github.com/you/your-week2-repo \
  --pdf your_report.pdf \
  --output-dir audit/report_onself_generated

# Repo-only audit (no PDF)
python main.py --repo https://github.com/user/repo
```

### 4. Docker

```bash
docker build -t automaton-auditor .

docker run --env-file .env \
  -v $(pwd)/audit:/app/audit \
  automaton-auditor \
  --repo https://github.com/peer/repo \
  --pdf /app/audit/report.pdf
```

---

## Project Structure

```
automaton-auditor/
├── src/
│   ├── state.py              # Evidence, JudicialOpinion, FinalVerdict, AgentState
│   ├── graph.py              # LangGraph StateGraph — fan-out/fan-in wiring
│   ├── llm_config.py         # Centralised Gemini model config (one place to update)
│   ├── nodes/
│   │   ├── detectives.py     # RepoInvestigator · DocAnalyst · VisionInspector
│   │   ├── judges.py         # Prosecutor · Defense · TechLead (parallel, structured output)
│   │   └── justice.py        # EvidenceAggregator · ChiefJustice · ReportGenerator
│   └── tools/
│       ├── git_tools.py      # Sandboxed git clone (tempfile), history analysis
│       ├── ast_tools.py      # Python ast module — structural code analysis
│       └── pdf_tools.py      # PDF ingestion, RAG-lite chunking, concept verification
├── rubric/
│   └── week2_rubric.json     # Machine-readable "Constitution" — 8 criteria
├── audit/
│   ├── report_bypeer_received/    # Report received from peer
│   ├── report_onpeer_generated/   # Reports you generated auditing peers
│   ├── report_onself_generated/   # Self-audit reports
│   └── langsmith_logs/            # LangSmith JSON trace exports
├── main.py                   # CLI entry point
├── pyproject.toml            # uv/pip dependencies
├── Dockerfile
└── .env.example
```

---

## Key Design Decisions

### Why `Annotated` reducers in `AgentState`?

Parallel nodes write to shared state simultaneously. Without reducers:
```python
# RACE CONDITION — parallel agents overwrite each other's evidence
state["evidences"] = my_detective_evidence  # ← Lost!
```

With `operator.ior`:
```python
# SAFE — each detective writes to its own key, dict is merged
evidences: Annotated[Dict[str, List[Evidence]], operator.ior]
# RepoInvestigator: {"repo": [...]}
# DocAnalyst:       {"doc":  [...]}   ← merged, not overwritten
```

### Why `.with_structured_output(JudicialOpinion)` on Judges?

LLMs without schema enforcement return freeform text — the Prosecutor charges
this as "Hallucination Liability" (max score: 2). Binding `JudicialOpinion` directly
ensures every judge returns a typed `score: int`, `argument: str`, `cited_evidence: List[str]`
that the ChiefJustice can apply deterministic rules against.

### Why Hardcoded Rules Before LLM Synthesis?

Gemini can be persuaded. The four hardcoded rules in `apply_deterministic_rules()` run
first and may **force a score** before the model sees the judicial arguments:

| Rule | Trigger | Override |
|------|---------|---------|
| Rule of Security | `os.system` without sandbox confirmed | Caps score at 3 |
| Rule of Evidence | Defense score 2+ above Prosecutor but repo contradicts | Defense overruled |
| Rule of High Variance | Score spread > 2 | Tech Lead is tie-breaker |
| Rule of Functionality | Tech Lead confirms modular architecture | Carries highest weight |

### Why `gemini-2.5-pro` for Chief Justice only?

The three Judge nodes run in parallel — 3 LLM calls simultaneously. Using `gemini-2.5-pro`
for all of them would be expensive and slow. The synthesis step (Chief Justice) is where
reasoning depth matters most: resolving dialectical conflict, writing precise dissent
summaries, generating file-level remediation. That warrants the pro model.

---

## Rubric Dimensions (8 criteria × 5 points = 40 max)

| Criterion | Key Forensic Check |
|-----------|--------------------|
| `git_forensics` | >3 atomic commits with Environment→Tools→Graph progression |
| `state_management` | Pydantic BaseModel + `Annotated[..., operator.add/ior]` reducers |
| `langgraph_architecture` | True parallel fan-out/fan-in — NOT a linear pipeline |
| `safe_tool_engineering` | `tempfile.TemporaryDirectory()` — no `os.system` |
| `judicial_nuance` | 3 judge personas, all using `.with_structured_output()`, parallel |
| `chief_justice_synthesis` | 4 hardcoded rules + `FinalVerdict` with dissent summary |
| `report_quality` | Structured Markdown: Summary → Scorecard → Breakdown → Remediation |
| `theoretical_depth` | Concepts explained architecturally, zero hallucinated file paths |

---

## Observability

Enable LangSmith to see the Judges arguing in real time:

```bash
# .env
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=ls__your_key_here
LANGCHAIN_PROJECT=automaton-auditor-week2
```

Then visit [smith.langchain.com](https://smith.langchain.com) → your project.
You'll see each parallel node's start/end time, Gemini inputs/outputs, and
the Chief Justice's full synthesis chain.
