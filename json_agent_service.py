"""Service layer: files in, answer out.

This file is optional.  The agent core (``json_agent_data.py``,
``json_agent_tools.py``, ``json_agent_llm.py``, ``json_agent_core.py`` and
``json_agent_prompts.py``) works on data you already have in memory; this file
sits on top and does the part before that:

* turns files into datasets - JSON, JSONL, CSV/TSV, Excel ``.xlsx`` /
  ``.xlsm`` / ``.xls``, a DataFrame, or plain dicts and lists;
* cleans table-like data - headers, empty rows, leading zeros, dates,
  merged cells, formulas;
* survives bad files - wrong extension, corrupt, empty, too big.  One bad
  file never stops the others; it gets an ``error`` in its report;
* reports exactly what it loaded, and caches it - a file by its path, size
  and modification time, bytes by their hash - so asking a second question
  about the same files re-reads nothing and rebuilds no schema or index;
* runs one agent, or several in parallel, over the loaded datasets, all
  sharing one rate limit.

Anything that is not a supported format gets a clear "unsupported format"
error listing the ones that are, rather than a parser traceback.

Everything stays in memory.  Nothing is written to disk or to a database.

Example::

    from json_agent_module.json_agent_service import JsonAgentService

    service = JsonAgentService(llm=llm, model="gpt-5.4-mini", verbose=True)
    result = service.ask(
        "Which client has the highest equity value at today's prices?",
        sources=["clients.json", "market.xlsx", {"fx": {"USDINR": 93.45}}],
    )
    print(result.response)
    print(result.load_report)

Needs ``pandas`` (plus ``openpyxl`` for ``.xlsx`` and ``xlrd`` for ``.xls``).
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import inspect
import io
import json
import math
import re
import threading
import time
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time as time_of_day, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:  # as a package
    from .json_agent_core import JsonAgent, JsonAgentResult
    from .json_agent_data import Dataset, JsonAgentConfig, estimate_tokens, normalise_text, prepare_data, to_number
    from .json_agent_llm import RateLimiter, detect_adapter
except ImportError:  # as loose files
    from json_agent_core import JsonAgent, JsonAgentResult  # type: ignore[no-redef]
    from json_agent_data import Dataset, JsonAgentConfig, estimate_tokens, normalise_text, prepare_data, to_number  # type: ignore[no-redef]
    from json_agent_llm import RateLimiter, detect_adapter  # type: ignore[no-redef]

__all__ = ["JsonAgentService", "LoadError", "load_source", "SourceReport"]


SUPPORTED_FORMATS = (".json", ".jsonl", ".ndjson", ".csv", ".tsv", ".txt", ".xlsx", ".xlsm", ".xls")

# Text that means "no value" in a spreadsheet or CSV cell.
BLANK_CELLS = {"", "-", "n/a", "n.a.", "na", "null", "none", "nan", "nat", "#n/a", "#value!", "#ref!", "#div/0!"}

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?")
_LEADING_ZERO = re.compile(r"0\d+")


class LoadError(Exception):
    """A source could not be read.  The message names the file and the reason."""


@dataclass
class SourceReport:
    """What happened to one source: format, size, counts and every warning.

    Goes into ``result.load_report`` and is shown in verbose output.
    """

    dataset_name: str
    format: str = ""
    records: int | None = None
    columns: list[str] = field(default_factory=list)
    sheets: list[str] = field(default_factory=list)
    sheet_columns: dict[str, list[str]] = field(default_factory=dict)
    sheet_records: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    size_bytes: int = 0
    load_ms: float = 0.0
    est_tokens_if_sent_whole: int = 0
    error: str | None = None

    def as_dict(self) -> dict:
        data = {
            "dataset_name": self.dataset_name,
            "format": self.format,
            "records": self.records,
            "columns": self.columns[:50],
            "sheets": self.sheets,
            "sheet_columns": {name: columns[:50] for name, columns in self.sheet_columns.items()},
            "sheet_records": self.sheet_records,
            "warnings": self.warnings,
            "size_bytes": self.size_bytes,
            "load_ms": round(self.load_ms, 1),
            "est_tokens_if_sent_whole": self.est_tokens_if_sent_whole,
        }
        if self.error:
            data["error"] = self.error
        return {key: value for key, value in data.items() if value not in (None, [], "")}


# ---------------------------------------------------------------------------
# 1. Reading bytes out of whatever the caller passed
# ---------------------------------------------------------------------------


def _read_source(source: Any, max_bytes: int) -> tuple[str, str, bytes | None, Any]:
    """Work out the name, the file type and the bytes of one source.

    Returns ``(name, suffix, raw bytes or None, already-parsed value or None)``.
    A ``dict``, ``list`` or DataFrame needs no reading, so it comes back as the
    last item.
    """
    if isinstance(source, (dict, list)):
        return ("data", "", None, source)

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise LoadError(f"{path}: the file does not exist")
        size = path.stat().st_size
        if size > max_bytes:
            raise LoadError(
                f"{path.name}: the file is {size / 1_048_576:.1f} MB, over the "
                f"{max_bytes / 1_048_576:.0f} MB limit (raise max_file_mb to allow it)"
            )
        if size == 0:
            raise LoadError(f"{path.name}: the file is empty")
        return (path.stem, path.suffix.lower(), path.read_bytes(), None)

    if isinstance(source, (bytes, bytearray)):
        return ("data", "", bytes(source), None)

    # A file-like object, for example FastAPI's UploadFile.file.
    read = getattr(source, "read", None)
    if callable(read):
        name = getattr(source, "name", None) or getattr(source, "filename", None) or "upload"
        raw = read()
        if inspect.isawaitable(raw):
            # FastAPI's UploadFile itself reads asynchronously; this runs in a thread.
            getattr(raw, "close", lambda: None)()
            raise LoadError(
                f"{name}: this upload can only be read with await; pass upload.file, "
                "or the bytes from await upload.read()"
            )
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        if len(raw) > max_bytes:
            raise LoadError(f"{name}: the upload is over the {max_bytes / 1_048_576:.0f} MB limit")
        if not raw:
            raise LoadError(f"{name}: the upload is empty")
        return (Path(str(name)).stem, Path(str(name)).suffix.lower(), raw, None)

    if type(source).__name__ == "DataFrame":
        return ("table", "", None, source)

    raise LoadError(f"cannot read a source of type {type(source).__name__}")


def _detect_format(name: str, raw: bytes | None, declared: str | None) -> str:
    """Pick the reader, using the real content when the extension lies.

    Exports are often named ``.xls`` while really being HTML or CSV, so the
    first bytes win whenever they say something definite.  Otherwise the
    extension is trusted: ``.jsonl`` and ``.json`` both start with ``{``, so
    only the name can tell them apart.
    """
    suffix = (declared or Path(name).suffix or "").lower()
    if suffix and suffix not in SUPPORTED_FORMATS:
        raise LoadError(f"{name}: '{suffix}' is not supported. Supported: {', '.join(SUPPORTED_FORMATS)}")

    if raw:
        head = raw[:4096].lstrip()
        if raw[:2] == b"PK":
            return ".xlsx"
        if raw[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
            return ".xls"
        if head[:5].lower() == b"<html" or head[:9].lower() == b"<!doctype":
            raise LoadError(f"{name}: this is an HTML file, not a spreadsheet; export it again as .xlsx or .csv")
        looks_json = head[:1] in (b"{", b"[")
        if suffix in (".xlsx", ".xlsm", ".xls"):
            # Named as a workbook but the bytes are plain text.
            return ".json" if looks_json else ".csv"
        if not suffix:
            return ".json" if looks_json else ".csv"
    return suffix or ".json"


def _decode_text(raw: bytes, report: SourceReport) -> str:
    """Turn bytes into text, finding the encoding and dropping the BOM."""
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    try:
        from charset_normalizer import from_bytes

        best = from_bytes(raw).best()
        if best is not None:
            report.warnings.append(f"text read as {best.encoding}")
            return str(best)
    except Exception:
        pass
    report.warnings.append("text read as cp1252 with unknown characters replaced")
    return raw.decode("cp1252", errors="replace")


# ---------------------------------------------------------------------------
# 2. JSON and JSON lines
# ---------------------------------------------------------------------------


# Files over this size are parsed with orjson, which is much faster but
# cannot report duplicate keys.
ORJSON_FROM_BYTES = 5_000_000


def _load_json(text: str, name: str, report: SourceReport) -> Any:
    """Parse JSON, reporting duplicate keys, NaN and syntax errors clearly.

    Small and normal files go through the built-in parser, which is the only
    one that can see duplicate keys.  Big files go through orjson when it is
    installed, which is several times faster; the duplicate-key check is
    skipped then, and the report says so rather than staying silent.
    """
    if len(text) > ORJSON_FROM_BYTES:
        try:
            import orjson
        except ImportError:
            orjson = None
        if orjson is not None:
            try:
                data = orjson.loads(text)
            except Exception:
                # orjson refuses NaN and Infinity, which Python's own json
                # writes by default.  The built-in parser below reads them, and
                # names the line and column when the file really is broken.
                pass
            else:
                report.warnings.append(
                    "read with orjson because the file is large; duplicate keys were not checked"
                )
                cleaned, replaced = _replace_non_finite(data)
                if replaced:
                    report.warnings.append(f"{replaced} NaN / Infinity value(s) became null")
                return cleaned

    duplicates: list[str] = []

    def pairs_hook(pairs: list[tuple[str, Any]]) -> dict:
        seen: dict[str, Any] = {}
        for key, value in pairs:
            if key in seen:
                duplicates.append(key)
            seen[key] = value  # the last value wins
        return seen

    try:
        data = json.loads(text, object_pairs_hook=pairs_hook)
    except json.JSONDecodeError as exc:
        raise LoadError(
            f"{name}: the JSON is not valid at line {exc.lineno}, column {exc.colno}: {exc.msg}. "
            "Comments and trailing commas are not allowed in JSON"
        ) from exc

    if duplicates:
        unique = list(dict.fromkeys(duplicates))[:5]
        report.warnings.append(
            f"{len(duplicates)} duplicate key(s), the last value was kept (e.g. {', '.join(unique)})"
        )

    cleaned, replaced = _replace_non_finite(data)
    if replaced:
        report.warnings.append(f"{replaced} NaN / Infinity value(s) became null")
    return cleaned


def _replace_non_finite(data: Any) -> tuple[Any, int]:
    """JSON allows NaN and Infinity; JSON data should not, so they become null."""
    count = 0
    stack: list[tuple[Any, Any, Any]] = [(None, None, data)]
    root = data
    while stack:
        parent, key, value = stack.pop()
        if isinstance(value, float) and not math.isfinite(value):
            count += 1
            if parent is None:
                root = None
            else:
                parent[key] = None
        elif isinstance(value, dict):
            stack.extend((value, child_key, child) for child_key, child in value.items())
        elif isinstance(value, list):
            stack.extend((value, index, child) for index, child in enumerate(value))
    return root, count


def _load_jsonl(text: str, name: str, report: SourceReport) -> list:
    """One JSON value per line; a bad line is skipped and reported by number."""
    records = []
    bad: list[int] = []
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            bad.append(number)
    if bad:
        report.warnings.append(f"{len(bad)} line(s) were not valid JSON and were skipped (lines {bad[:5]})")
    if not records:
        raise LoadError(f"{name}: no valid JSON line was found")
    cleaned, replaced = _replace_non_finite(records)
    if replaced:
        report.warnings.append(f"{replaced} NaN / Infinity value(s) became null")
    return cleaned


# ---------------------------------------------------------------------------
# 3. Tables: CSV and Excel to records
# ---------------------------------------------------------------------------


def _csv_grid(text: str, name: str, report: SourceReport) -> list[list[Any]]:
    """Read a delimited text file into a grid of strings."""
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except Exception:
        delimiter = "\t" if name.endswith(".tsv") or sample.count("\t") > sample.count(",") else ","
    if delimiter != ",":
        report.warnings.append(f"delimiter detected as {delimiter!r}")
    # skipinitialspace: in "a, b" the space belongs to the separator.  Without
    # it a quoted field after ", " is split at its own commas, and an id such
    # as " 00123" escapes the leading-zero check and loses its zeros.
    reader = csv.reader(io.StringIO(text), delimiter=delimiter, skipinitialspace=True)
    return [list(row) for row in reader]


def _excel_grids(raw: bytes, name: str, suffix: str, report: SourceReport) -> dict[str, list[list[Any]]]:
    """Read every sheet of a workbook into a grid.

    Hidden sheets and rows are included and flagged; empty sheets are
    skipped with a warning.
    """
    if suffix == ".xls":
        try:
            import pandas as pd

            book = pd.read_excel(io.BytesIO(raw), sheet_name=None, header=None, dtype=object, engine="xlrd")
        except ImportError as exc:  # pragma: no cover - depends on the machine
            raise LoadError(f"{name}: reading .xls needs the 'xlrd' package ({exc})") from exc
        except Exception as exc:
            raise LoadError(f"{name}: the workbook could not be read ({type(exc).__name__}: {exc})") from exc
        return {str(sheet): frame.values.tolist() for sheet, frame in book.items()}

    try:
        from openpyxl import load_workbook
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise LoadError(f"{name}: reading .xlsx needs the 'openpyxl' package ({exc})") from exc

    try:
        # data_only=True gives the last calculated value of a formula.  A file
        # written by a program and never opened in Excel has no such value, so
        # those cells read as empty; _uncalculated_formulas counts them, so the
        # report can say so instead of showing a column of blanks.
        workbook = load_workbook(io.BytesIO(raw), data_only=True, read_only=False)
    except Exception as exc:
        text = str(exc).lower()
        if "password" in text or "encrypted" in text:
            raise LoadError(f"{name}: the workbook is password protected") from exc
        raise LoadError(f"{name}: the workbook could not be read ({type(exc).__name__}: {exc})") from exc

    grids: dict[str, list[list[Any]]] = {}
    for sheet in workbook.worksheets:
        if sheet.sheet_state != "visible":
            report.warnings.append(f"sheet '{sheet.title}' is hidden and was included")
        rows = [list(row) for row in sheet.iter_rows(values_only=True)]
        # Merged cells hold their value in the first cell only.
        merged = list(getattr(sheet, "merged_cells", []).ranges) if getattr(sheet, "merged_cells", None) else []
        if merged:
            report.warnings.append(f"sheet '{sheet.title}' has {len(merged)} merged cell range(s)")
            for cell_range in merged:
                value = sheet.cell(cell_range.min_row, cell_range.min_col).value
                for row_index in range(cell_range.min_row, cell_range.max_row + 1):
                    for column_index in range(cell_range.min_col, cell_range.max_col + 1):
                        if row_index - 1 < len(rows) and column_index - 1 < len(rows[row_index - 1]):
                            rows[row_index - 1][column_index - 1] = value
        hidden_rows = [number for number, dimension in sheet.row_dimensions.items() if dimension.hidden]
        if hidden_rows:
            report.warnings.append(f"sheet '{sheet.title}' has {len(hidden_rows)} hidden row(s), included")
        grids[sheet.title] = rows
    workbook.close()
    uncalculated = _uncalculated_formulas(raw)
    if uncalculated:
        report.warnings.append(
            f"{uncalculated} formula cell(s) have no saved value (the workbook was written by a program and "
            "never recalculated in Excel), so they read as empty; open and save it in Excel, or export the "
            "values, to read them"
        )
    return grids


# A cell of a sheet's XML, its formula and its saved value.  Prefixes such as
# "x:" are allowed, since some writers use a namespace prefix.
_XML_CELL_RE = re.compile(rb"<(?:\w+:)?c\b[^>]*?(?<!/)>(.*?)</(?:\w+:)?c>", re.S)
_XML_FORMULA_RE = re.compile(rb"<(?:\w+:)?f\b")
_XML_VALUE_RE = re.compile(rb"<(?:\w+:)?v>[^<]+</(?:\w+:)?v>")


def _uncalculated_formulas(raw: bytes) -> int:
    """How many formula cells were saved without a value.

    openpyxl can only read the value Excel saved with a formula; a workbook
    produced by a script has the formula and no value.  The sheet XML says
    which cells those are, so they are counted straight from it.
    """
    count = 0
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            for member in archive.namelist():
                if not (member.startswith("xl/worksheets/") and member.endswith(".xml")):
                    continue
                xml = archive.read(member)
                if b"<f" not in xml and b":f" not in xml:
                    continue
                for cell in _XML_CELL_RE.finditer(xml):
                    body = cell.group(1)
                    if _XML_FORMULA_RE.search(body) and not _XML_VALUE_RE.search(body):
                        count += 1
    except Exception:  # pragma: no cover - not a readable zip; openpyxl already read it
        return count
    return count


def _is_blank(value: Any) -> bool:
    """Is this cell empty?  Covers blanks, NaN and NaT alike."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str):
        return normalise_text(value) in BLANK_CELLS
    return False


def _find_header(grid: list[list[Any]]) -> int:
    """Find the real header row, skipping title rows above it.

    The header is the first row where most cells are non-empty text and the
    row below it has about as many filled cells.
    """
    for index, row in enumerate(grid[:20]):
        filled = [cell for cell in row if not _is_blank(cell)]
        if len(filled) < 2:
            continue
        textish = sum(1 for cell in filled if isinstance(cell, str) and to_number(cell).status != "ok")
        if textish < max(1, len(filled) * 0.6):
            continue
        below = grid[index + 1] if index + 1 < len(grid) else []
        if len([cell for cell in below if not _is_blank(cell)]) >= max(1, len(filled) - 2):
            return index
    return 0


def _clean_headers(row: Sequence[Any], report: SourceReport, where: str = "") -> list[str]:
    """Tidy the column names: trim, de-duplicate, name the blank ones.

    Duplicates become ``Amount`` and ``Amount_2``; a blank becomes
    ``column_3``.  A made-up name never takes a name another column already
    has, so no two columns can share a name and overwrite each other's
    values.  Every rename is reported.
    """
    raws = ["" if _is_blank(cell) else re.sub(r"\s+", " ", str(cell)).strip() for cell in row]
    planned = {raw or f"column_{index + 1}" for index, raw in enumerate(raws)}
    names: list[str] = []
    used: set[str] = set()
    renames: list[str] = []
    for index, (cell, raw) in enumerate(zip(row, raws)):
        name = raw or f"column_{index + 1}"
        if raw != str(cell).strip() and raw:
            renames.append(f"{str(cell).strip()!r} -> {name!r}")
        if not raw:
            renames.append(f"blank column {index + 1} -> {name!r}")
        if name in used:
            number = 2
            while f"{name}_{number}" in used or f"{name}_{number}" in planned:
                number += 1
            new_name = f"{name}_{number}"
            renames.append(f"{name!r} -> {new_name!r} (duplicate)")
            name = new_name
        used.add(name)
        names.append(name)
    if renames:
        report.warnings.append(
            where + "columns renamed: " + "; ".join(renames[:5]) + (" ..." if len(renames) > 5 else "")
        )
    return names


def _convert_column(values: list[Any], report: SourceReport, column: str, where: str = "") -> list[Any]:
    """Give one column a single type, keeping ids safe.

    Every cell is read as text first and converted per column afterwards.
    Doing it the other way round is what turns an account number like
    ``00123`` into ``123``.
    """
    present = [value for value in values if not _is_blank(value)]
    if not present:
        return [None] * len(values)

    texts = [value.strip() for value in present if isinstance(value, str)]
    # An id with a leading zero or more than 15 digits must stay text: past 15
    # digits a float cannot hold the value exactly any more.  Checked on the
    # trimmed text, so " 00123" from a CSV written with ", " is caught too.
    if any(_LEADING_ZERO.fullmatch(text) or (text.isdigit() and len(text) > 15) for text in texts):
        report.warnings.append(where + f"column {column!r} kept as text (leading zeros or very long numbers)")
        return [None if _is_blank(value) else str(value).strip() for value in values]

    def convert(value: Any) -> Any:
        if _is_blank(value):
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return _plain_number(value)
        if isinstance(value, datetime):
            # Excel stores every date as a timestamp; drop a midnight time so a
            # date reads as 2025-10-05, not 2025-10-05T00:00:00.
            return value.date().isoformat() if value.time() == time_of_day(0, 0) else value.isoformat()
        if isinstance(value, (date, time_of_day)):
            return value.isoformat()
        text = str(value).strip()
        lowered = text.casefold()
        if lowered in ("true", "false"):
            return lowered == "true"
        if _ISO_DATE.fullmatch(text):
            return text
        number = to_number(text)
        # Thousand separators are safe to remove here. Currency symbols and
        # percent signs are left in the text on purpose, so the tools convert
        # them per value and say so in the result.
        if number.status == "ok" and number.note in (None, "thousand separators removed"):
            return int(number.value) if number.integral else float(number.value)
        return text

    converted = [convert(value) for value in values]
    kinds = {type(value).__name__ for value in converted if value is not None}
    if len(kinds) > 1 and kinds - {"int", "float"}:
        # A mixed column stays as it is; the tools convert value by value.
        report.warnings.append(where + f"column {column!r} has mixed types ({', '.join(sorted(kinds))})")
    return converted


def _plain_number(value: Any) -> Any:
    """numpy / pandas numbers become plain Python ones.

    Otherwise an ``int64`` fails both a type check and JSON encoding.
    """
    try:
        item = value.item()  # numpy scalar
    except AttributeError:
        item = value
    if isinstance(item, float):
        if math.isnan(item) or math.isinf(item):
            return None
        return int(item) if item.is_integer() else item
    return item


def _grid_to_records(
    grid: list[list[Any]],
    report: SourceReport,
    header_row: int | None = None,
    label: str | None = None,
) -> list[dict]:
    """Turn a grid of cells into records, cleaned.

    ``label`` is the sheet name when the grid comes from a workbook, so every
    warning says which sheet it is about and the column lists do not overwrite
    each other.
    """
    where = f"sheet '{label}': " if label else ""
    note = lambda message: report.warnings.append(where + message)  # noqa: E731

    # Keep each row's number in the file / sheet, so a warning can point at it.
    numbered = [(number, row) for number, row in enumerate(grid, start=1) if any(not _is_blank(cell) for cell in row)]
    dropped = len(grid) - len(numbered)
    if dropped:
        note(f"{dropped} empty row(s) dropped")
    if not numbered:
        return []
    rows = [row for _, row in numbered]

    start = _find_header(rows) if header_row is None else header_row
    if start > 0:
        note(f"{start} title row(s) above the header were skipped")
    names = _clean_headers(rows[start], report, where)
    body = numbered[start + 1 :]
    if not body:
        return []

    width = len(names)
    columns: list[list[Any]] = [[] for _ in range(width)]
    overflow: list[int] = []
    for number, row in body:
        for index in range(width):
            columns[index].append(row[index] if index < len(row) else None)
        if any(not _is_blank(cell) for cell in row[width:]):
            overflow.append(number)
    if overflow:
        # Usually an amount such as 1,200 written without quotes in a CSV:
        # every value after it moves one column to the right.
        note(
            f"{len(overflow)} row(s) have more filled cells than the header has columns; the extra cells "
            f"were dropped and the values of those rows may sit in the wrong columns (rows {overflow[:5]})"
        )

    keep: list[int] = []
    for index, column in enumerate(columns):
        if all(_is_blank(value) for value in column):
            continue
        keep.append(index)
    if len(keep) < width:
        empty = [names[index] for index in range(width) if index not in set(keep)]
        note(
            f"{len(empty)} empty column(s) dropped: "
            + ", ".join(repr(name) for name in empty[:10])
            + (" ..." if len(empty) > 10 else "")
        )

    converted = {names[index]: _convert_column(columns[index], report, names[index], where) for index in keep}
    found = [names[index] for index in keep]
    if label:
        report.sheet_columns[label] = found
    else:
        report.columns = found
    return [
        {name: values[row_index] for name, values in converted.items()}
        for row_index in range(len(body))
    ]


def _frame_to_records(frame: Any, report: SourceReport) -> list[dict]:
    """A pandas DataFrame, cleaned the same way as a CSV."""
    grid = [list(frame.columns)] + frame.astype(object).values.tolist()
    return _grid_to_records(grid, report, header_row=0)


# ---------------------------------------------------------------------------
# 4. One source -> one dataset
# ---------------------------------------------------------------------------


def load_source(
    source: Any,
    name: str | None = None,
    max_file_mb: float = 200.0,
    excel_sheets_as_datasets: bool = False,
    header_row: int | None = None,
) -> tuple[dict[str, Any], SourceReport]:
    """Load one source into one or more datasets.

    Args:
        source: a path, bytes, a file-like object, a dict / list, or a DataFrame.
        name: the dataset name; taken from the file name when not given.
        max_file_mb: refuse anything bigger, checked before reading it, so a
            huge file fails in a line instead of exhausting memory.
        excel_sheets_as_datasets: one dataset per sheet instead of one dataset
            per workbook with the sheets as keys.
        header_row: force the header row of a table (0-based), skipping the
            automatic detection.

    Returns:
        ``({dataset name: data}, report)``.

    Raises:
        LoadError: the source could not be read; the message says why.
    """
    started = time.monotonic()
    report = SourceReport(dataset_name=name or "data")
    source_name, source_suffix, raw, parsed = _read_source(source, int(max_file_mb * 1_048_576))

    # A name given by the caller wins, and it may carry the file type with it,
    # for example bytes passed as "export.xls".
    if name:
        given = Path(name)
        dataset_name = given.stem if given.suffix else name
        declared = (given.suffix or source_suffix).lower()
    else:
        dataset_name = source_name
        declared = source_suffix
    report.dataset_name = dataset_name
    report.size_bytes = len(raw) if raw else 0

    if parsed is not None:
        if type(parsed).__name__ == "DataFrame":
            report.format = "dataframe"
            data: Any = _frame_to_records(parsed, report)
        else:
            report.format = "json"
            data = parsed
        datasets = {dataset_name: data}
    else:
        suffix = _detect_format(f"{dataset_name}{declared}", raw, declared)
        report.format = suffix.lstrip(".")
        if suffix in (".xlsx", ".xlsm", ".xls"):
            grids = _excel_grids(raw, source_name, ".xls" if suffix == ".xls" else ".xlsx", report)
            sheets: dict[str, Any] = {}
            for sheet_name, grid in grids.items():
                records = _grid_to_records(grid, report, header_row, label=sheet_name)
                if not records:
                    report.warnings.append(f"sheet '{sheet_name}' is empty and was skipped")
                    continue
                sheets[sheet_name] = records
                report.sheet_records[sheet_name] = len(records)
            if not sheets:
                raise LoadError(f"{source_name}: the workbook has no sheet with data")
            report.sheets = list(sheets)
            if excel_sheets_as_datasets:
                datasets = {f"{dataset_name}_{sheet}" if len(sheets) > 1 else dataset_name: rows for sheet, rows in sheets.items()}
            elif len(sheets) == 1:
                datasets = {dataset_name: next(iter(sheets.values()))}
            else:
                datasets = {dataset_name: sheets}
        else:
            text = _decode_text(raw, report)
            if suffix == ".json":
                datasets = {dataset_name: _load_json(text, source_name, report)}
            elif suffix in (".jsonl", ".ndjson"):
                datasets = {dataset_name: _load_jsonl(text, source_name, report)}
            else:
                grid = _csv_grid(text, source_name, report)
                records = _grid_to_records(grid, report, header_row)
                if not records:
                    raise LoadError(f"{source_name}: no rows were found")
                datasets = {dataset_name: records}

    first = next(iter(datasets.values()))
    if report.sheet_records:
        report.records = sum(report.sheet_records.values())
        if not report.columns and report.sheet_columns:
            report.columns = next(iter(report.sheet_columns.values()))
    else:
        report.records = len(first) if isinstance(first, (list, dict)) else None
    report.est_tokens_if_sent_whole = sum(estimate_tokens(value) for value in datasets.values())
    report.load_ms = (time.monotonic() - started) * 1000
    return datasets, report


# ---------------------------------------------------------------------------
# 5. The service: files in, answer out
# ---------------------------------------------------------------------------


class JsonAgentService:
    """Answers questions about files, with one agent or several.

    One service can serve many requests.  The only shared state is the load
    cache and the rate limiter, both safe across threads, so it is safe to use
    from a web app.  ``aask`` loads and prepares in a worker thread, so the
    event loop stays free; ``ask`` is safe in a thread pool.

    Args:
        llm: the model object, as for :class:`JsonAgent`.  Checked here, so an
            object the agent cannot drive fails at once, not on the first question.
        model: the deployment / model name, needed for a raw OpenAI or Anthropic client.
        config: limits.  The rate limits default to about 90% of one Azure
            gpt-5.4-mini quota; set them from your own deployment's.
        verbose: ``False``, ``True`` or ``2``.
        limiter: share one limiter across several services if they use the
            same deployment.
        excel_sheets_as_datasets: one dataset per sheet instead of per workbook.
        cache_size: how many loaded files are kept in memory (least recently
            used first out); ``0`` turns the cache off.
        instructions: your own instructions for every question - business
            definitions, conventions, tone.  ``ask`` / ``aask`` can add more
            per question.

    Example:
        >>> service = JsonAgentService(llm=llm, model="gpt-5.4-mini")      # doctest: +SKIP
        >>> result = service.ask("How many clients?", sources=["clients.json"])  # doctest: +SKIP
    """

    def __init__(
        self,
        llm: Any,
        model: str | None = None,
        config: JsonAgentConfig | None = None,
        verbose: bool | int = False,
        limiter: RateLimiter | None = None,
        excel_sheets_as_datasets: bool = False,
        cache_size: int = 16,
        instructions: str | None = None,
    ):
        # excel_sheets_as_datasets splits a workbook with many unrelated sheets
        # into one dataset per sheet.  The default keeps a workbook together,
        # with its sheets as keys, which is what a question usually needs.
        self.llm = llm
        self.model = model
        self.config = config or JsonAgentConfig()
        self.adapter = detect_adapter(llm, model, self.config.max_output_tokens)
        self.verbose = verbose
        self.excel_sheets_as_datasets = excel_sheets_as_datasets
        self.cache_size = max(0, int(cache_size))
        self.instructions = instructions
        # One limiter for every agent of this service, so the quota is shared
        # by the main agent, the sub-agents and the compaction calls.
        self.limiter = limiter or RateLimiter(
            self.config.requests_per_minute,
            self.config.tokens_per_minute,
            self.config.max_concurrent_llm_calls,
        )
        # key -> (datasets as loaded, the report, the Dataset objects built on
        # them, what drop_null_fields / exclude_fields removed).  Keeping the
        # Dataset objects is what makes a second question skip the schema,
        # the search index and the size count, not only the parsing.
        self._cache: OrderedDict[str, tuple[dict[str, Any], SourceReport, dict[str, Dataset], dict[str, dict]]] = OrderedDict()
        self._lock = threading.Lock()

    # -- loading -----------------------------------------------------------

    def load(self, sources: Any) -> tuple[dict[str, Any], list[SourceReport]]:
        """Load every source into datasets, keeping going when one fails.

        Args:
            sources: one source, a list of sources, or ``{name: source}`` to
                choose the dataset names yourself.

        Returns:
            ``({dataset name: data}, [report per source])``.  A source that
            failed has ``error`` set in its report and no dataset.  With
            ``drop_null_fields`` or ``exclude_fields`` set, the data is what
            is left after them.
        """
        datasets, reports, _ = self._load(sources)
        return datasets, reports

    def _load(self, sources: Any) -> tuple[dict[str, Any], list[SourceReport], dict[str, Dataset]]:
        """:meth:`load`, plus a ready :class:`Dataset` for every dataset."""
        items = self._as_items(sources)
        datasets: dict[str, Any] = {}
        objects: dict[str, Dataset] = {}
        reports: list[SourceReport] = []
        seen_hashes: dict[str, str] = {}

        for name, source in items:
            key = self._cache_key(source, name)
            built: dict[str, Dataset] | None = None
            try:
                if key is not None and key in seen_hashes:
                    reports.append(
                        SourceReport(
                            dataset_name=seen_hashes[key],
                            warnings=["the same file was passed twice; it was loaded once"],
                        )
                    )
                    continue
                cached = self._cache_get(key) if key is not None else None
                if cached is not None:
                    loaded, pristine, built, removed = cached
                    loaded = dict(loaded)
                    report = replace(pristine, warnings=pristine.warnings + ["loaded from cache"])
                else:
                    loaded, report = load_source(
                        source, name, self.config.max_file_mb, self.excel_sheets_as_datasets
                    )
                    loaded, removed = self._clean(loaded, report)
                    if key is not None:
                        built = {}
                        # A copy of the report goes in, so what this request
                        # adds to it (a rename) does not stick to later ones.
                        self._cache_put(key, (loaded, replace(report, warnings=list(report.warnings)), built, removed))
            except LoadError as error:
                reports.append(SourceReport(dataset_name=name or "data", error=str(error)))
                continue
            except Exception as error:  # pragma: no cover - unexpected reader bug
                reports.append(
                    SourceReport(dataset_name=name or "data", error=f"{type(error).__name__}: {error}")
                )
                continue

            renamed = {}
            for dataset_name, value in loaded.items():
                final = dataset_name
                suffix = 2
                while final in datasets:  # two files with the same name
                    final = f"{dataset_name}_{suffix}"
                    suffix += 1
                if final != dataset_name:
                    report.warnings.append(f"renamed to '{final}' because '{dataset_name}' was taken")
                renamed[final] = value
                objects[final] = self._dataset(built, final, dataset_name, value, removed.get(dataset_name))
            datasets.update(renamed)
            report.dataset_name = ", ".join(renamed)
            if key is not None:
                seen_hashes[key] = report.dataset_name
            reports.append(report)

            if len(datasets) > self.config.max_datasets:
                reports.append(
                    SourceReport(
                        dataset_name="(stopped)",
                        error=f"more than {self.config.max_datasets} datasets; the rest were not loaded",
                    )
                )
                break

        return datasets, reports, objects

    def _dataset(
        self, built: dict[str, Dataset] | None, final: str, original: str, data: Any, removed: dict | None
    ) -> Dataset:
        """The Dataset for one loaded dataset, reused from the cache when it is there."""
        if built is None or final != original:
            return Dataset(final, data, self.config, removed=removed)
        with self._lock:
            dataset = built.get(original)
            if dataset is None:
                dataset = built[original] = Dataset(original, data, self.config, removed=removed)
        return dataset

    def _clean(self, loaded: dict[str, Any], report: SourceReport) -> tuple[dict[str, Any], dict[str, dict]]:
        """Apply ``drop_null_fields`` / ``exclude_fields`` once, at load, and report it."""
        if not (self.config.drop_null_fields or self.config.exclude_fields):
            return loaded, {}
        cleaned: dict[str, Any] = {}
        removed_by_name: dict[str, dict] = {}
        for name, value in loaded.items():
            data, removed = prepare_data(value, self.config.drop_null_fields, self.config.exclude_fields)
            cleaned[name] = data
            removed_by_name[name] = removed
            where = f"{name}: " if len(loaded) > 1 else ""
            if removed.get("null_fields"):
                report.warnings.append(f"{where}{removed['null_fields']} null field(s) removed (drop_null_fields)")
            if removed.get("excluded"):
                shown = ", ".join(f"{entry} x{count}" for entry, count in list(removed["excluded"].items())[:8])
                report.warnings.append(f"{where}excluded field(s) removed: {shown}")
        report.est_tokens_if_sent_whole = sum(estimate_tokens(value) for value in cleaned.values())
        return cleaned, removed_by_name

    def _cache_get(self, key: str) -> tuple | None:
        with self._lock:
            entry = self._cache.get(key)
            if entry is not None:
                self._cache.move_to_end(key)
            return entry

    def _cache_put(self, key: str, entry: tuple) -> None:
        """Keep a loaded source, dropping the least recently used past ``cache_size``.

        Without a bound, a long-running service that sees many files would
        hold every one of them in memory for good.
        """
        if self.cache_size <= 0:
            return
        with self._lock:
            self._cache[key] = entry
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)

    @staticmethod
    def _is_source(item: Any) -> bool:
        """Is this one thing that is read as one source - a path, bytes, an
        upload (anything with ``read``) or a DataFrame?"""
        return (
            isinstance(item, (str, Path, bytes, bytearray))
            or callable(getattr(item, "read", None))
            or type(item).__name__ == "DataFrame"
        )

    @staticmethod
    def _as_items(sources: Any) -> list[tuple[str | None, Any]]:
        """Normalise the ``sources`` argument into ``[(name, source), ...]``.

        An upload or a DataFrame is one source on its own, never something to
        iterate - iterating would read an upload line by line, and a DataFrame
        column name by column name.
        """
        if sources is None:
            return []
        if isinstance(sources, Mapping):
            return [(str(name), value) for name, value in sources.items()]
        if JsonAgentService._is_source(sources) or not isinstance(sources, Iterable):
            return [(None, sources)]
        if isinstance(sources, list):
            # A bare list could be one JSON dataset or a list of sources.
            is_source = JsonAgentService._is_source
            if all(isinstance(item, Mapping) or is_source(item) for item in sources) and any(
                is_source(item) for item in sources
            ):
                return [(None, item) for item in sources]
            return [(None, sources)]
        return [(None, item) for item in sources]

    @staticmethod
    def _cache_key(source: Any, name: str | None = None) -> str | None:
        """What identifies a loaded source, so the same file is read only once.

        A path by where it is, its size and when it last changed; bytes by
        their hash.  The dataset name is part of it: the same file asked for
        under another name is loaded under that name.
        """
        named = f"|{name}" if name else ""
        if isinstance(source, (str, Path)):
            path = Path(source)
            try:
                stat = path.stat()
            except OSError:
                return None
            return hashlib.sha256(f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}{named}".encode()).hexdigest()
        if isinstance(source, (bytes, bytearray)):
            digest = hashlib.sha256(bytes(source))
            digest.update(named.encode())
            return digest.hexdigest()
        return None

    # -- asking ------------------------------------------------------------

    def ask(
        self,
        question: str,
        sources: Any = None,
        mode: str = "auto",
        datasets: Mapping[str, Any] | None = None,
        instructions: str | None = None,
    ) -> JsonAgentResult:
        """Load the sources and answer the question (synchronous).

        Args:
            question: what to answer.
            sources: files, bytes, uploads, DataFrames, dicts or lists - or
                ``{name: source}`` to name the datasets yourself, which is the
                clearest way to pass JSON you already have, such as API responses.
            mode: ``auto`` (the LLM chooses one agent or several),
                ``single`` (always one agent) or ``multi`` (always split).
            datasets: already-loaded datasets to add to the loaded ones.
            instructions: your own instructions for this question, added to
                the ones the service was created with.

        The UTC time is taken first, when the question is received, and that
        one time is given to every LLM call made for it.
        """
        received = datetime.now(timezone.utc)
        agent, reports, failure = self._prepare(sources, datasets, mode, instructions)
        if failure is not None:
            return failure
        result = agent.run(question, now=received)
        result.load_report = [report.as_dict() for report in reports]
        return result

    async def aask(
        self,
        question: str,
        sources: Any = None,
        mode: str = "auto",
        datasets: Mapping[str, Any] | None = None,
        instructions: str | None = None,
    ) -> JsonAgentResult:
        """Load the sources and answer the question (asynchronous, for FastAPI).

        Reading files is blocking work, so it runs in a worker thread and the
        event loop keeps serving other requests meanwhile.

        The UTC time is taken first, when the question is received, and that
        one time is given to every LLM call made for it.
        """
        received = datetime.now(timezone.utc)
        agent, reports, failure = await asyncio.to_thread(self._prepare, sources, datasets, mode, instructions)
        if failure is not None:
            return failure
        result = await agent.arun(question, now=received)
        result.load_report = [report.as_dict() for report in reports]
        return result

    def _prepare(
        self, sources: Any, datasets: Mapping[str, Any] | None, mode: str, instructions: str | None = None
    ) -> tuple[JsonAgent | None, list[SourceReport], JsonAgentResult | None]:
        """Load everything and build the agent, or explain why we cannot.

        No sources at all, or every source failing, comes back as
        ``invalid_input`` with each file's reason rather than as an
        exception.
        """
        loaded, reports, objects = self._load(sources)
        if datasets:
            # Handed over as they are: the agent applies drop_null_fields /
            # exclude_fields to them itself.
            for name, value in dict(datasets).items():
                loaded[name] = value
                objects[name] = value

        if not loaded:
            failed = [f"{report.dataset_name}: {report.error}" for report in reports if report.error]
            message = (
                "None of the sources could be loaded:\n- " + "\n- ".join(failed)
                if failed
                else "No data was given. Pass sources=[...] or datasets={...}."
            )
            return (
                None,
                reports,
                JsonAgentResult(
                    response=message,
                    status="invalid_input",
                    stopped_reason="invalid_input",
                    load_report=[report.as_dict() for report in reports],
                ),
            )

        agent = JsonAgent(
            self.adapter,
            datasets=objects,
            verbose=self.verbose,
            model=self.model,
            config=self.config,
            limiter=self.limiter,
            name="service",
            mode=mode,
            instructions="\n".join(part for part in (self.instructions, instructions) if part) or None,
        )
        context: list[str] = []
        failed = [report for report in reports if report.error]
        if failed:
            # The agent is told which files are missing, so the answer can say so.
            context.append(
                "Some sources could not be loaded: "
                + "; ".join(f"{report.dataset_name} ({report.error})" for report in failed)
            )
        notes = self._load_notes(reports)
        if notes:
            context.append(notes)
        if context:
            agent.extra_context = "\n".join(context)
        return agent, reports, None

    @staticmethod
    def _load_notes(reports: Sequence[SourceReport]) -> str | None:
        """What loading changed or noticed, for the model to take into account.

        A dropped column, a shifted row or a formula with no value is something
        an answer may have to mention; leaving it in the load report alone
        hides it from the one reading the data.
        """
        skip = ("loaded from cache", "the same file was passed twice", "delimiter detected", "read with orjson")
        lines = []
        for report in reports:
            if report.error:
                continue
            useful = [warning for warning in report.warnings if not warning.startswith(skip)]
            if useful:
                lines.append(
                    f"- {report.dataset_name}: " + "; ".join(useful[:6]) + (" ..." if len(useful) > 6 else "")
                )
        if not lines:
            return None
        return ("Loading notes - what was changed or noticed while the data was read:\n" + "\n".join(lines))[:2000]
