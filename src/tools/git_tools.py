"""
Git forensic tools for the RepoInvestigator detective.
All git operations run in sandboxed temporary directories.
"""

import ast
import json
import os
import subprocess
import tempfile
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def clone_repo(repo_url: str, target_dir: str) -> Tuple[bool, str]:
    """
    Clone a repository into target_dir.
    Uses subprocess with timeout and error capture — never os.system.
    Returns (success, message).
    """
    try:
        result = subprocess.run(
            ["git", "clone", "--depth", "50", repo_url, target_dir],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0:
            return False, f"Clone failed: {result.stderr.strip()}"
        return True, "Clone successful"
    except subprocess.TimeoutExpired:
        return False, "Clone timed out after 120 seconds"
    except FileNotFoundError:
        return False, "git binary not found in PATH"
    except Exception as e:
        return False, f"Unexpected error during clone: {e}"


def extract_git_history(repo_path: str) -> Dict[str, Any]:
    """
    Forensic Protocol C: Analyse git commit history.
    Returns structured data about commit count, progression, and timestamps.
    """
    try:
        result = subprocess.run(
            ["git", "log", "--oneline", "--reverse", "--format=%H|%ai|%s"],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=repo_path,
        )
        if result.returncode != 0:
            return {"error": result.stderr.strip(), "commits": [], "count": 0}

        commits = []
        for line in result.stdout.strip().splitlines():
            if not line.strip():
                continue
            parts = line.split("|", 2)
            if len(parts) == 3:
                commits.append({
                    "hash": parts[0],
                    "timestamp": parts[1],
                    "message": parts[2],
                })

        # Assess commit narrative quality
        count = len(commits)
        messages = [c["message"].lower() for c in commits]

        progression_keywords = {
            "setup": ["setup", "init", "environment", "install", "scaffold"],
            "tools": ["tool", "ast", "git", "parser", "detective", "investigator"],
            "graph": ["graph", "orchestrat", "langgraph", "node", "edge", "judge", "justice"],
        }

        narrative_score = {}
        for phase, keywords in progression_keywords.items():
            narrative_score[phase] = any(
                any(kw in msg for kw in keywords) for msg in messages
            )

        monolithic = count <= 2 or (count >= 1 and any(
            m in ["initial commit", "add all files", "bulk upload", "first commit"]
            for m in messages
        ))

        return {
            "commits": commits,
            "count": count,
            "narrative_phases_detected": narrative_score,
            "is_monolithic": monolithic,
            "atomic_progression": count > 3 and sum(narrative_score.values()) >= 2,
        }
    except Exception as e:
        return {"error": str(e), "commits": [], "count": 0}


def scan_file_tree(repo_path: str) -> Dict[str, Any]:
    """
    Walk the repo and return a structured file inventory.
    """
    file_tree = {}
    critical_paths = [
        "src/graph.py", "src/state.py",
        "src/nodes/detectives.py", "src/nodes/judges.py", "src/nodes/justice.py",
        "src/tools/git_tools.py", "src/tools/ast_tools.py",
        "rubric/week2_rubric.json",
        "pyproject.toml", "requirements.txt",
        "README.md", "Dockerfile",
        ".env.example",
    ]

    for cp in critical_paths:
        full = Path(repo_path) / cp
        file_tree[cp] = full.exists()

    # Also collect all .py files
    py_files = []
    for root, _, files in os.walk(repo_path):
        # Skip hidden dirs
        rel_root = os.path.relpath(root, repo_path)
        if any(part.startswith(".") for part in rel_root.split(os.sep)):
            continue
        for f in files:
            if f.endswith(".py"):
                py_files.append(os.path.join(rel_root, f))

    file_tree["_all_py_files"] = py_files
    return file_tree


def read_file_safe(path: str, max_bytes: int = 50_000) -> Optional[str]:
    """Read a file safely, truncating if too large."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read(max_bytes)
        if len(content) == max_bytes:
            content += "\n... [TRUNCATED]"
        return content
    except Exception:
        return None
