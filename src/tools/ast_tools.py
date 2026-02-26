"""
AST forensic tools for structural code analysis.
Uses Python's built-in ast module — never regex for structural checks.
"""

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class GraphAnalysis:
    """Result of analysing a LangGraph StateGraph definition."""
    has_state_graph: bool = False
    has_pydantic_state: bool = False
    has_typed_dict_state: bool = False
    has_annotated_reducers: bool = False
    parallel_fan_out_detected: bool = False
    parallel_fan_in_detected: bool = False
    nodes: List[str] = field(default_factory=list)
    edges: List[Dict[str, str]] = field(default_factory=list)
    state_class_snippet: Optional[str] = None
    security_issues: List[str] = field(default_factory=list)
    structured_output_used: bool = False
    tempfile_used: bool = False


def _extract_source_segment(source: str, node: ast.AST) -> str:
    """Extract the source lines for an AST node."""
    lines = source.splitlines()
    start = node.lineno - 1
    end = getattr(node, "end_lineno", node.lineno)
    return "\n".join(lines[start:end])


def analyze_graph_structure(path: str) -> GraphAnalysis:
    """
    Forensic Protocol B: Parse Python files and detect LangGraph patterns.
    Uses AST — not string search — for reliable structural detection.
    """
    result = GraphAnalysis()
    target = Path(path)

    # Collect all Python files to scan
    py_files = []
    if target.is_file():
        py_files = [target]
    elif target.is_dir():
        py_files = list(target.rglob("*.py"))

    for py_file in py_files:
        try:
            source = py_file.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source, filename=str(py_file))
        except SyntaxError:
            continue

        _scan_tree(tree, source, result)

    return result


def _scan_tree(tree: ast.Module, source: str, result: GraphAnalysis) -> None:
    """Walk an AST and populate GraphAnalysis fields."""

    # Collect all import names for quick lookup
    imported_names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in getattr(node, "names", []):
                imported_names.add(alias.asname or alias.name)

    for node in ast.walk(tree):

        # Detect StateGraph instantiation
        if isinstance(node, ast.Call):
            func_name = _get_call_name(node)
            if func_name and "StateGraph" in func_name:
                result.has_state_graph = True

            # Detect .with_structured_output() calls
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in ("with_structured_output", "bind_tools"):
                    result.structured_output_used = True

            # Security check: raw os.system
            if func_name in ("os.system", "subprocess.call") and node.args:
                result.security_issues.append(
                    f"Potentially unsafe call: {func_name} at line {node.lineno}"
                )

        # Detect tempfile usage (sandboxing)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in getattr(node, "names", []):
                name = alias.name
                if "tempfile" in name:
                    result.tempfile_used = True

        # Detect Pydantic BaseModel subclasses
        if isinstance(node, ast.ClassDef):
            bases = [_get_call_name(b) or "" for b in node.bases]
            if any("BaseModel" in b for b in bases):
                result.has_pydantic_state = True
            if any("TypedDict" in b for b in bases):
                result.has_typed_dict_state = True
                # Check for Annotated reducers in TypedDict
                for item in ast.walk(node):
                    if isinstance(item, ast.Subscript):
                        subscript_str = ast.dump(item)
                        if "Annotated" in subscript_str and (
                            "operator" in subscript_str or "add" in subscript_str
                        ):
                            result.has_annotated_reducers = True

        # Detect add_node / add_edge calls to map graph wiring
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if isinstance(call.func, ast.Attribute):
                method = call.func.attr

                if method == "add_node" and call.args:
                    node_name = _extract_string_arg(call.args[0])
                    if node_name:
                        result.nodes.append(node_name)

                elif method == "add_edge" and len(call.args) >= 2:
                    src = _extract_string_arg(call.args[0])
                    dst = _extract_string_arg(call.args[1])
                    if src and dst:
                        result.edges.append({"from": src, "to": dst})

                elif method == "add_conditional_edges":
                    # Fan-out indicator
                    result.parallel_fan_out_detected = True

    # Heuristic: detect parallel branches by checking if multiple nodes share
    # the same source in the edge list (fan-out) or same destination (fan-in)
    if result.edges:
        from collections import Counter
        src_counts = Counter(e["from"] for e in result.edges)
        dst_counts = Counter(e["to"] for e in result.edges)
        if any(v >= 2 for v in src_counts.values()):
            result.parallel_fan_out_detected = True
        if any(v >= 2 for v in dst_counts.values()):
            result.parallel_fan_in_detected = True


def _get_call_name(node: ast.expr) -> Optional[str]:
    """Resolve a callable AST node to a dotted name string."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _get_call_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return None


def _extract_string_arg(node: ast.expr) -> Optional[str]:
    """Extract a string constant from an AST argument node."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def analyze_judges_file(path: str) -> Dict[str, Any]:
    """
    Forensic Protocol Phase 3: Check judges.py for structured output enforcement.
    """
    result = {
        "file_exists": False,
        "structured_output_found": False,
        "pydantic_schema_bound": False,
        "retry_logic_found": False,
        "raw_llm_calls": 0,
    }

    p = Path(path)
    if not p.exists():
        return result

    result["file_exists"] = True
    try:
        source = p.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source)
    except Exception:
        return result

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _get_call_name(node.func) if isinstance(node.func, (ast.Name, ast.Attribute)) else ""
            if name and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("with_structured_output", "bind_tools"):
                    result["structured_output_found"] = True
                    # Check if JudicialOpinion is passed as schema
                    for arg in node.args + [kw.value for kw in node.keywords]:
                        if isinstance(arg, ast.Name) and arg.id == "JudicialOpinion":
                            result["pydantic_schema_bound"] = True

        # Detect retry / error handling patterns
        if isinstance(node, (ast.Try, ast.ExceptHandler)):
            result["retry_logic_found"] = True

    return result
