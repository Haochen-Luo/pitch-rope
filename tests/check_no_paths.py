#!/usr/bin/env python3
"""Fail if any source file contains a hard-coded path: absolute paths, `~`, drive letters, server paths, or literal
directories of the root layout (which pitch_rope/paths.py alone defines).

    python tests/check_no_paths.py
"""

from __future__ import annotations

import io
import os
import re
import sys
import tokenize

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SKIP_DIRS = {".git", "__pycache__", ".venv"}
ALLOW_FILES = {os.path.join("pitch_rope", "paths.py")}  # defines the layout (docstring shows it)
# string-literal patterns that are paths
BAD = [
    (re.compile(r"^(/|\\)[A-Za-z0-9_.-]+/"), "absolute path"),
    (re.compile(r"^[A-Za-z]:[\/]"), "drive letter path"),
    (re.compile(r"(^|\s)~/"), "home-relative path"),
    (re.compile(r"/root\b|/home/|/mnt/|/data/|/tmp/|/usr/|/opt/|/workspace"), "server-style path"),
    (re.compile(r"(^|[\s'\"(])(outputs|logs|models|runs|heads|\.venv[\w-]*|third_party)/"), "relative layout directory"),
    (re.compile(r"(^|[\s'\"(])data/(synthetic|replay|nsynth|benchmarks|soundfonts)"), "relative layout directory"),
]
# URL-like and remote names are fine
OK = re.compile(r"^(https?://|[a-z]+://)|^/(health|analyze/upload)|^application/|^audio/|^text/|^image/")


def strings(path: str):
    with open(path, "rb") as f:
        src = f.read().decode("utf-8")
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.STRING:
                yield tok.start[0], tok.string
    except tokenize.TokenError:
        return


def main() -> int:
    bad = []
    for dp, dns, fns in os.walk(ROOT):
        dns[:] = [d for d in dns if d not in SKIP_DIRS]
        for fn in fns:
            rel = os.path.relpath(os.path.join(dp, fn), ROOT)
            if rel in ALLOW_FILES or rel == os.path.join("tests", "check_no_paths.py"):
                continue
            full = os.path.join(dp, fn)
            if fn.endswith(".py"):
                for line, lit in strings(full):
                    if lit.lstrip("rbfRBF").startswith(('"""', "'''")):
                        continue  # docstrings document the layout; only code literals are checked
                    body = lit.strip("'\"")
                    if " " in body.strip() and "{" not in body:
                        continue  # prose / messages, not a path
                    if "\n" in body and len(body) > 200:  # docstring / prose: still check below per line
                        pass
                    for ln in body.split("\n"):
                        if OK.search(ln.strip()):
                            continue
                        for pat, why in BAD:
                            if pat.search(ln):
                                bad.append(f"{rel}:{line}: {why}: {ln.strip()[:90]}")
                                break
            elif fn.endswith((".yaml", ".yml", ".txt", ".md", ".toml")):
                with open(full, encoding="utf-8") as f:
                    for i, ln in enumerate(f, 1):
                        if "/path/to/root" in ln:
                            continue
                        # documentation shows the layout below <root>; only absolute / home / drive paths are errors there
                        for pat, why in (BAD[:3] if fn.endswith((".md", ".txt")) else BAD):
                            if pat.search(ln.replace("<root>/", "")):
                                bad.append(f"{rel}:{i}: {why}: {ln.strip()[:90]}")
                                break
    for b in bad:
        print(b)
    print(f"{len(bad)} hard-coded path(s) found" if bad else "no hard-coded paths")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
