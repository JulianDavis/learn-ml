"""Shared test helpers for Module 1."""

import ast
import inspect
import textwrap


def names_used(obj) -> set[str]:
    """Every identifier and attribute name in the code of a function or
    method. Comments and docstrings do not count."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(obj)))
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            used.add(node.attr)
        elif isinstance(node, ast.Name):
            used.add(node.id)
    return used


def assert_written_by_hand(obj, *forbidden: str) -> None:
    used = names_used(obj)
    assert "NotImplementedError" not in used, "not implemented yet"
    hit = used & set(forbidden)
    assert not hit, f"write this by hand; do not use {sorted(hit)}"
