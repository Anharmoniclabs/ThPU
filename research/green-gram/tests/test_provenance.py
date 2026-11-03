"""Keep the measured implementation tied to the input journal, definition by definition."""
import ast
from pathlib import Path
import json

from thpu_engine import journal


def definitions(source):
    lines = source.splitlines()
    result = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            first_line = min([node.lineno] + [d.lineno for d in node.decorator_list])
            result[node.name] = lines[first_line - 1:node.end_lineno]
    return result


def test_journal_implementations_match_the_uploaded_notebook():
    path = Path(__file__).resolve().parents[1] / "evidence" / "ThPU_CUDA_GreenGram_Journal.ipynb"
    notebook = json.loads(path.read_text())
    original = definitions("".join(notebook["cells"][3]["source"]))
    extracted = definitions(Path(journal.__file__).read_text())
    assert set(original) == set(extracted) - {"configure_journal_runtime"}
    for name in original:
        assert extracted[name] == original[name], name
