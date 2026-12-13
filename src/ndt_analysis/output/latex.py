"""Writers for the tables: LaTeX fragments that the report `\\input`s, plus a
plain CSV copy of each table for use outside the report.

Numbers are wrapped in siunitx's `\\num{}`, which applies the report's
locale (decimal comma, digit grouping), so the Python side never deals with
number localisation.
"""

import csv
import math
import re
from collections.abc import Sequence

from ..core.config import TABLES_DIR

_SPECIAL_CHARACTERS = {"%": r"\%", "&": r"\&", "#": r"\#", "_": r"\_", "$": r"\$"}


def escape(text: str) -> str:
    """Escape the characters that would break plain text inside a table cell."""
    return "".join(_SPECIAL_CHARACTERS.get(char, char) for char in text)


def num(value: float, significant: int = 4) -> str:
    """`\\num{}` with `significant` digits, never dropping integer digits.

    Very small or very large magnitudes switch to scientific notation.
    """
    if value == 0 or not math.isfinite(value):
        return rf"\num{{{value:g}}}"
    magnitude = math.floor(math.log10(abs(value)))
    if magnitude < -4 or magnitude >= 9:
        return rf"\num{{{value:.{significant - 1}e}}}"
    decimals = max(0, significant - 1 - magnitude)
    return rf"\num{{{value:.{decimals}f}}}"


def write_tabular(
    name: str,
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    column_format: str,
    group_size: int | None = None,
    header_above: str | None = None,
) -> None:
    """Write a booktabs `tabular` with pre-formatted cells.

    `group_size` adds a `\\midrule` every that many rows, to separate blocks
    such as the rows of different clients; within a block, a first-column
    value equal to the one above is left blank. `header_above` is an extra,
    already formatted header line (e.g. `\\multicolumn` groups) placed above
    `header`.

    Writes `tables/tex/<name>.tex` and `tables/csv/<name>.csv`.
    """
    lines = [rf"\begin{{tabular}}{{{column_format}}}", r"\toprule"]
    if header_above:
        lines.append(header_above)
    lines += [" & ".join(header) + r" \\", r"\midrule"]
    for index, row in enumerate(rows):
        starts_group = group_size is not None and group_size > 0 and index % group_size == 0
        if starts_group and index:
            lines.append(r"\midrule")
        cells = list(row)
        if group_size and not starts_group and cells[0] == rows[index - 1][0]:
            cells[0] = ""
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    tex_path = TABLES_DIR / "tex" / f"{name}.tex"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text("\n".join(lines), encoding="utf-8")

    _write_csv(name, header, rows, header_above)


# --- CSV copy ---------------------------------------------------------------

_SYMBOLS = {
    r"\theta": "θ",
    r"\beta": "β",
    r"\mu": "μ",
    r"\sigma": "σ",
    r"\times": "×",
    r"\mid": "|",
}
_COMBINING = {r"\hat": "\u0302", r"\bar": "\u0304"}


def to_plain_text(cell: str) -> str:
    """Turn a LaTeX table cell into plain text (`\\num{0.5}` → `0.5`, `$\\hat\\beta$` → `β̂`)."""
    text = re.sub(r"\\(?:num|mathrm|mathbb|mathcal)\{([^{}]*)\}", r"\1", cell)
    text = text.replace("{,}", ".")
    for command, character in _SYMBOLS.items():
        text = re.sub(re.escape(command) + r"(?![a-zA-Z])", character, text)
    for command, mark in _COMBINING.items():
        text = re.sub(re.escape(command) + r"\s*\{?(\\?\w)\}?", r"\1" + mark, text)
    text = re.sub(r"\\([%&#_$])", r"\1", text)
    text = text.replace("\\ ", " ").replace("$", "")
    text = re.sub(r"(?<!\\)[{}]", "", text)
    return " ".join(text.split())


def _expand_header_above(header_above: str) -> list[str]:
    """One plain-text cell per column of a header line with `\\multicolumn` groups."""
    cells = []
    for cell in header_above.split(r"\\")[0].split("&"):
        match = re.match(r"\s*\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}\s*$", cell)
        if match:
            cells += [to_plain_text(match.group(2))] * int(match.group(1))
        else:
            cells.append(to_plain_text(cell))
    return cells


def _write_csv(
    name: str, header: Sequence[str], rows: Sequence[Sequence[str]], header_above: str | None
) -> None:
    columns = [to_plain_text(cell) for cell in header]
    if header_above:
        groups = _expand_header_above(header_above)
        columns = [" - ".join(part for part in pair if part) for pair in zip(groups, columns, strict=True)]
    path = TABLES_DIR / "csv" / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows([to_plain_text(cell) for cell in row] for row in rows)
