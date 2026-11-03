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
* reports exactly what it loaded, and caches it by content hash, so asking
  a second question about the same files re-reads nothing;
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

import csv
import hashlib
import io
import json
import math
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, time as time_of_day
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:  # as a package
    from .json_agent_core import JsonAgent, JsonAgentResult
    from .json_agent_data import JsonAgentConfig, estimate_tokens, normalise_text, to_number
    from .json_agent_llm import RateLimiter
except ImportError:  # as loose files
    from json_agent_core import JsonAgent, JsonAgentResult  # type: ignore[no-redef]
    from json_agent_data import JsonAgentConfig, estimate_tokens, normalise_text, to_number  # type: ignore[no-redef]
    from json_agent_llm import RateLimiter  # type: ignore[no-redef]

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

            data = orjson.loads(text)
            report.warnings.append(
                "read with orjson because the file is large; duplicate keys were not checked"
            )
            cleaned, replaced = _replace_non_finite(data)
            if replaced:
                report.warnings.append(f"{replaced} NaN / Infinity value(s) became null")
            return cleaned
        except ImportError:
            pass
        except Exception as exc:
            raise LoadError(f"{name}: the JSON is not valid ({exc})") from exc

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
    return records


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
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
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
        # written by a script was never calculated, so those cells are empty;
        # that is warned about rather than read as a missing value.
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
    return grids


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
    ``column_3``.  Every rename is reported.
    """
    names: list[str] = []
    seen: dict[str, int] = {}
    renames: list[str] = []
    for index, cell in enumerate(row):
        raw = "" if _is_blank(cell) else re.sub(r"\s+", " ", str(cell)).strip()
        name = raw or f"column_{index + 1}"
        if raw != str(cell).strip() and raw:
            renames.append(f"{str(cell).strip()!r} -> {name!r}")
        if not raw:
            renames.append(f"blank column {index + 1} -> {name!r}")
        if name in seen:
            seen[name] += 1
            new_name = f"{name}_{seen[name]}"
            renames.append(f"{name!r} -> {new_name!r} (duplicate)")
            name = new_name
        else:
            seen[name] = 1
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

    texts = [value for value in present if isinstance(value, str)]
    # An id with a leading zero or more than 15 digits must stay text: past 15
    # digits a float cannot hold the value exactly any more.
    if any(_LEADING_ZERO.fullmatch(text) or (text.isdigit() and len(text) > 15) for text in texts):
        report.warnings.append(where + f"column {column!r} kept as text (leading zeros or very long numbers)")
        return [None if _is_blank(value) else str(value) for value in values]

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

    rows = [row for row in grid if any(not _is_blank(cell) for cell in row)]
    dropped = len(grid) - len(rows)
    if dropped:
        note(f"{dropped} empty row(s) dropped")
    if not rows:
        return []

    start = _find_header(rows) if header_row is None else header_row
    if start > 0:
        note(f"{start} title row(s) above the header were skipped")
    names = _clean_headers(rows[start], report, where)
    body = rows[start + 1 :]
    if not body:
        return []

    width = len(names)
    columns: list[list[Any]] = [[] for _ in range(width)]
    for row in body:
        for index in range(width):
            columns[index].append(row[index] if index < len(row) else None)

    keep: list[int] = []
    for index, column in enumerate(columns):
        if all(_is_blank(value) for value in column):
            continue
        keep.append(index)
    if len(keep) < width:
        note(f"{width - len(keep)} empty column(s) dropped")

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
    cache and the rate limiter, both protected by a lock, so it is safe to use
    from a web app.  ``aask`` is fully async; ``ask`` is safe in a thread
    pool.

    Args:
        llm: the model object, as for :class:`JsonAgent`.
        model: the deployment / model name, needed for a raw OpenAI client.
        config: limits.  The rate limits default to about 90% of one Azure
            gpt-5.4-mini quota; set them from your own deployment's.
        verbose: ``False``, ``True`` or ``2``.
        limiter: share one limiter across several services if they use the
            same deployment.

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
    ):
        # excel_sheets_as_datasets splits a workbook with many unrelated sheets
        # into one dataset per sheet.  The default keeps a workbook together,
        # with its sheets as keys, which is what a question usually needs.
        self.llm = llm
        self.model = model
        self.config = config or JsonAgentConfig()
        self.verbose = verbose
        self.excel_sheets_as_datasets = excel_sheets_as_datasets
        # One limiter for every agent of this service, so the quota is shared
        # by the main agent, the sub-agents and the compaction calls.
        self.limiter = limiter or RateLimiter(
            self.config.requests_per_minute,
            self.config.tokens_per_minute,
            self.config.max_concurrent_llm_calls,
        )
        self._cache: dict[str, tuple[dict[str, Any], SourceReport]] = {}
        self._lock = threading.Lock()

    # -- loading -----------------------------------------------------------

    def load(self, sources: Any) -> tuple[dict[str, Any], list[SourceReport]]:
        """Load every source into datasets, keeping going when one fails.

        Args:
            sources: one source, a list of sources, or ``{name: source}`` to
                choose the dataset names yourself.

        Returns:
            ``({dataset name: data}, [report per source])``.  A source that
            failed has ``error`` set in its report and no dataset.
        """
        items = self._as_items(sources)
        datasets: dict[str, Any] = {}
        reports: list[SourceReport] = []
        seen_hashes: dict[str, str] = {}

        for name, source in items:
            key = self._cache_key(source)
            try:
                if key is not None:
                    if key in seen_hashes:
                        reports.append(
                            SourceReport(
                                dataset_name=seen_hashes[key],
                                warnings=["the same file was passed twice; it was loaded once"],
                            )
                        )
                        continue
                    with self._lock:
                        cached = self._cache.get(key)
                    if cached is not None:
                        loaded, report = dict(cached[0]), cached[1]
                        report = SourceReport(**{**report.__dict__, "warnings": report.warnings + ["loaded from cache"]})
                    else:
                        loaded, report = load_source(
                            source, name, self.config.max_file_mb, self.excel_sheets_as_datasets
                        )
                        with self._lock:
                            self._cache[key] = (loaded, report)
                else:
                    loaded, report = load_source(
                        source, name, self.config.max_file_mb, self.excel_sheets_as_datasets
                    )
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

        return datasets, reports

    @staticmethod
    def _as_items(sources: Any) -> list[tuple[str | None, Any]]:
        """Normalise the ``sources`` argument into ``[(name, source), ...]``."""
        if sources is None:
            return []
        if isinstance(sources, Mapping):
            return [(str(name), value) for name, value in sources.items()]
        if isinstance(sources, (str, Path, bytes, bytearray)) or not isinstance(sources, Iterable):
            return [(None, sources)]
        if isinstance(sources, list):
            # A bare list could be one JSON dataset or a list of sources.
            if all(isinstance(item, (str, Path, bytes, bytearray, Mapping)) for item in sources) and any(
                isinstance(item, (str, Path, bytes, bytearray)) for item in sources
            ):
                return [(None, item) for item in sources]
            return [(None, sources)]
        return [(None, item) for item in sources]

    @staticmethod
    def _cache_key(source: Any) -> str | None:
        """Content hash of a file, so the same file is read only once."""
        if isinstance(source, (str, Path)):
            path = Path(source)
            try:
                stat = path.stat()
            except OSError:
                return None
            return hashlib.sha256(f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()
        if isinstance(source, (bytes, bytearray)):
            return hashlib.sha256(bytes(source)).hexdigest()
        return None

    # -- asking ------------------------------------------------------------

    def ask(
        self,
        question: str,
        sources: Any = None,
        mode: str = "auto",
        datasets: Mapping[str, Any] | None = None,
    ) -> JsonAgentResult:
        """Load the sources and answer the question (synchronous).

        Args:
            question: what to answer.
            sources: files, bytes, uploads, dicts or lists.
            mode: ``auto`` (the LLM chooses one agent or several),
                ``single`` (always one agent) or ``multi`` (always split).
            datasets: already-loaded datasets to add to the loaded ones.
        """
        agent, reports, failure = self._prepare(sources, datasets, mode)
        if failure is not None:
            return failure
        result = agent.run(question)
        result.load_report = [report.as_dict() for report in reports]
        return result

    async def aask(
        self,
        question: str,
        sources: Any = None,
        mode: str = "auto",
        datasets: Mapping[str, Any] | None = None,
    ) -> JsonAgentResult:
        """Load the sources and answer the question (asynchronous, for FastAPI)."""
        agent, reports, failure = self._prepare(sources, datasets, mode)
        if failure is not None:
            return failure
        result = await agent.arun(question)
        result.load_report = [report.as_dict() for report in reports]
        return result

    def _prepare(
        self, sources: Any, datasets: Mapping[str, Any] | None, mode: str
    ) -> tuple[JsonAgent | None, list[SourceReport], JsonAgentResult | None]:
        """Load everything and build the agent, or explain why we cannot.

        No sources at all, or every source failing, comes back as
        ``invalid_input`` with each file's reason rather than as an
        exception.
        """
        loaded, reports = self.load(sources)
        if datasets:
            loaded.update(dict(datasets))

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
            self.llm,
            datasets=loaded,
            verbose=self.verbose,
            model=self.model,
            config=self.config,
            limiter=self.limiter,
            name="service",
            mode=mode,
        )
        failed = [report for report in reports if report.error]
        if failed:
            # The agent is told which files are missing, so the answer can say so.
            agent.extra_context = "Some sources could not be loaded: " + "; ".join(
                f"{report.dataset_name} ({report.error})" for report in failed
            )
        return agent, reports, None
