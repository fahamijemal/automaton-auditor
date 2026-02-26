"""
Automaton Auditor — Entry Point

Usage:
    python main.py --repo https://github.com/user/repo --pdf report.pdf
    python main.py --repo https://github.com/user/repo  # PDF optional
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

# Load .env before importing anything that needs API keys
load_dotenv()

from src.graph import graph
from src.state import AgentState


def load_rubric(rubric_path: str = "rubric/week2_rubric.json") -> list:
    """Load the rubric dimensions from JSON."""
    p = Path(rubric_path)
    if not p.exists():
        print(f"[WARN] Rubric not found at {rubric_path}, using empty rubric")
        return []
    with open(p) as f:
        data = json.load(f)
    return data.get("dimensions", [])


def run_audit(repo_url: str, pdf_path: str = "", output_dir: str = "audit/reports") -> str:
    """
    Run the full Digital Courtroom audit pipeline.
    Returns the path to the generated report.
    """
    print(f"\n🏛️  AUTOMATON AUDITOR — DIGITAL COURTROOM")
    print(f"{'='*55}")
    print(f"📦 Repository : {repo_url}")
    print(f"📄 PDF Report : {pdf_path or 'NOT PROVIDED'}")
    print(f"{'='*55}\n")

    rubric_dimensions = load_rubric()
    if not rubric_dimensions:
        print("[ERROR] No rubric dimensions loaded. Cannot proceed.")
        sys.exit(1)

    # Build initial state
    initial_state: AgentState = {
        "repo_url": repo_url,
        "pdf_path": pdf_path,
        "rubric_dimensions": rubric_dimensions,
        "evidences": {},
        "opinions": [],
        "aggregated_evidence": None,
        "verdicts": None,
        "final_report": "",
        "errors": [],
    }

    print("🕵️  Dispatching Detective Swarm (parallel)...")
    print("   ├── RepoInvestigator — cloning and scanning code")
    print("   ├── DocAnalyst      — parsing PDF report")
    print("   └── VisionInspector — analysing diagrams")
    print()

    # Run the graph
    result = graph.invoke(initial_state)

    final_report = result.get("final_report", "")
    errors = result.get("errors", [])

    if errors:
        print(f"\n⚠️  Audit completed with {len(errors)} errors:")
        for e in errors:
            print(f"   - {e}")

    # Save report
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    repo_slug = repo_url.rstrip("/").split("/")[-1][:30]
    report_path = Path(output_dir) / f"audit_{repo_slug}_{timestamp}.md"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(final_report)

    print(f"\n✅ Audit complete. Report saved to: {report_path}")

    # Print score summary
    verdicts = result.get("verdicts", [])
    if verdicts:
        total = sum(v.final_score for v in verdicts)
        max_score = len(rubric_dimensions) * 5
        print(f"📊 Total Score: {total}/{max_score} ({int(100*total/max_score)}%)")
        print(f"\nCriterion scores:")
        for v in verdicts:
            bar = "█" * v.final_score + "░" * (5 - v.final_score)
            print(f"   {v.criterion_id:<30} [{bar}] {v.final_score}/5")

    return str(report_path)


def main():
    parser = argparse.ArgumentParser(
        description="Automaton Auditor — Digital Courtroom for AI code review"
    )
    parser.add_argument("--repo", required=True, help="GitHub repository URL to audit")
    parser.add_argument("--pdf", default="", help="Path to the submission PDF report")
    parser.add_argument(
        "--output-dir",
        default="audit/reports",
        help="Directory to save the audit report (default: audit/reports)",
    )
    args = parser.parse_args()

    # Validate PDF path if provided
    if args.pdf and not Path(args.pdf).exists():
        print(f"[ERROR] PDF file not found: {args.pdf}")
        sys.exit(1)

    run_audit(args.repo, args.pdf, args.output_dir)


if __name__ == "__main__":
    main()
