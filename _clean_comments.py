"""
One-shot comment cleaner for Air3D.

Removes all # comments from every .py file under src/ and from run.py,
collapses runs of blank / whitespace-only lines to at most 2 blank lines,
and normalises the run.py module docstring (strips the odd double-spacing).

Safe: uses Python's tokenize module so comments inside string literals
are never touched.
"""

import io
import re
import tokenize
from pathlib import Path

ROOT = Path(__file__).parent

# --- files to process --------------------------------------------------------

TARGET_FILES = (
    list(ROOT.glob("src/**/*.py"))
    + list(ROOT.glob("run.py"))
)


# --- helpers -----------------------------------------------------------------

def _remove_comments(source: str) -> str:
    """Strip all Python COMMENT tokens from *source*."""
    lines = source.splitlines(keepends=True)

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except tokenize.TokenError:
        return source          # leave files that can't be tokenised unchanged

    # Collect (row, col_start) of each comment token  (row is 1-based)
    comment_positions: list[tuple[int, int]] = []
    for tok_type, _, tok_start, _, _ in tokens:
        if tok_type == tokenize.COMMENT:
            comment_positions.append(tok_start)

    if not comment_positions:
        return source

    new_lines = list(lines)

    # Process in reverse so earlier line indices stay stable.
    for row, col in reversed(comment_positions):
        idx = row - 1
        line = new_lines[idx]
        before = line[:col].rstrip()

        if before.strip() == "":
            # Entire line is a comment: mark for removal.
            new_lines[idx] = None          # type: ignore[call-overload]
        else:
            # Inline comment: keep the code part, drop the comment.
            eol = "\n" if line.endswith("\n") else ""
            new_lines[idx] = before + eol

    return "".join(ln for ln in new_lines if ln is not None)


def _collapse_blank_lines(source: str) -> str:
    """Replace runs of blank / whitespace-only lines with a single blank line."""
    # Also strip trailing whitespace from every line.
    cleaned: list[str] = []
    blank_run = 0

    for line in source.splitlines(keepends=True):
        stripped = line.rstrip()
        if stripped == "":
            blank_run += 1
            if blank_run <= 1:          # allow at most 1 consecutive blank line
                cleaned.append("\n")
        else:
            blank_run = 0
            cleaned.append(stripped + "\n")

    return "".join(cleaned)


def _fix_run_py_docstring(source: str) -> str:
    """
    The run.py module docstring was written with a blank line between every
    content line (e.g. `\n\nPipeline per frame\n\n------------------\n\n`).
    Collapse those internal double-newlines to single newlines so the
    docstring reads normally.
    """
    # Match the opening triple-quote, everything up to the first closing
    # triple-quote, then replace internal \n\n with \n.
    def _reformat(m: re.Match) -> str:
        inner = m.group(1)
        inner = re.sub(r"\n\n", "\n", inner)
        return '"""\n' + inner + '"""'

    return re.sub(r'"""\n(.*?)"""', _reformat, source, count=1, flags=re.DOTALL)


# --- main --------------------------------------------------------------------

def process_file(path: Path) -> None:
    try:
        original = path.read_text(encoding="utf-8")
    except Exception as exc:
        print(f"  SKIP  (read error) {path.relative_to(ROOT)}: {exc}")
        return

    result = _remove_comments(original)
    result = _collapse_blank_lines(result)

    if path.name == "run.py":
        result = _fix_run_py_docstring(result)

    if result != original:
        path.write_text(result, encoding="utf-8")
        print(f"  CLEANED  {path.relative_to(ROOT)}")
    else:
        print(f"  no change  {path.relative_to(ROOT)}")


def main() -> None:
    print(f"Processing {len(TARGET_FILES)} file(s) …\n")
    for fp in sorted(TARGET_FILES):
        process_file(fp)
    print("\nDone.")


if __name__ == "__main__":
    main()
