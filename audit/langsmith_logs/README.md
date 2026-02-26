# LangSmith Traces

After running an audit with `LANGCHAIN_TRACING_V2=true`, your traces will appear at:
https://smith.langchain.com/projects/automaton-auditor-week2

## Exporting Traces

1. Go to your LangSmith project
2. Click on a run → "Export" → "JSON"
3. Save to this folder as `trace_<timestamp>.json`

## What to Look For

- **Parallel execution timing**: RepoInvestigator, DocAnalyst, VisionInspector should start simultaneously
- **Fan-in barrier**: EvidenceAggregator starts only after all three detectives complete
- **Judge arguments**: See Prosecutor, Defense, and TechLead each rendering opinions on the same evidence
- **Chief Justice rules**: Watch for deterministic rule application before LLM synthesis
