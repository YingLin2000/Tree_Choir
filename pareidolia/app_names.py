"""Read PAL_NAMES from app.py without importing the Flask app (which loads CLIP)."""
import ast
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pal_names():
    tree = ast.parse(open(os.path.join(ROOT, "app.py"), encoding="utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "PAL_NAMES" for t in node.targets):
            return ast.literal_eval(node.value)
    return ["A tree"]
