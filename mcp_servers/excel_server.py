"""Read a bounded set of workbooks from the local Excel folder."""

from contextlib import contextmanager
from datetime import date, time, timedelta
from itertools import chain, islice
import os
from pathlib import Path
from typing import Annotated
import unicodedata
from zipfile import ZipFile

from openpyxl import load_workbook
from pydantic import Field

ROOT = Path(os.environ.get("EXCEL_DIR", "/srv/voice/excel"))
MAX_ROWS = 10_000
MAX_COLUMNS = 24
Name = Annotated[str, Field(min_length=1, max_length=255)]
Limit = Annotated[int, Field(ge=1, le=10)]


def supported(path: Path) -> bool:
    return path.suffix.lower() in {".xlsx", ".xlsm"} and not path.name.startswith("~$")


@contextmanager
def open_local(workbook: str):
    path = ROOT / workbook
    if any(char in workbook for char in "/\\:") or not supported(path):
        raise ValueError("Use a workbook filename returned by list_workbooks.")
    if path.is_symlink() or not path.is_file():
        raise ValueError("Workbook not found in the Excel folder.")
    if path.stat().st_size > 25 * 1024**2:
        raise ValueError("Workbook exceeds the 25 MiB size limit.")
    with path.open("rb") as source:
        with ZipFile(source) as archive:
            if sum(item.file_size for item in archive.infolist()) > 128 * 1024**2:
                raise ValueError("Workbook exceeds the 128 MiB expanded size limit.")
        source.seek(0)
        # AICODE-NOTE: Cached formula values are read without evaluating formulas or opening links.
        book = load_workbook(source, read_only=True, data_only=True, keep_links=False)
        try:
            yield book
        finally:
            book.close()


def list_workbooks(offset: Annotated[int, Field(ge=0)] = 0) -> dict:
    """اعرض أسماء ملفات إكسل المحلية على دفعات."""
    files = sorted(path.name for path in ROOT.iterdir()
                   if supported(path) and not path.is_symlink() and path.is_file()) if ROOT.is_dir() else []
    return {"workbooks": files[offset:offset + 10],
            "next_offset": offset + 10 if len(files) > offset + 10 else None}


def list_sheets(workbook: Name) -> dict:
    """اعرض أسماء الأوراق في ملف إكسل."""
    with open_local(workbook) as book:
        return {"sheets": [sheet.title for sheet in book.worksheets]}


def workbook_key(name: str) -> str:
    clean = "".join(char for char in name.strip().casefold() if not unicodedata.combining(char))
    return clean.translate(str.maketrans("أإآىة", "ااايه")).removeprefix("ال")


def preview_workbook(workbook: Name) -> dict:
    """لخّص أوراق ملف إكسل وصفوفه. يقبل الاسم المختصر بدون الامتداد."""
    if not Path(workbook).suffix:
        if any(char in workbook for char in "/\\:"):
            raise ValueError("Use a local workbook name.")
        key = workbook_key(workbook)
        matches = [path.name for path in ROOT.iterdir() if supported(path) and
                   not path.is_symlink() and path.is_file() and workbook_key(path.stem) == key] if ROOT.is_dir() else []
        if len(matches) != 1:
            return {"choices": sorted(matches)[:10]}
        workbook = matches[0]
    with open_local(workbook) as book:
        sheets = []
        for sheet in book.worksheets[:4]:
            records = rows(book, sheet.title, 1, min(sheet.max_row or MAX_ROWS, MAX_ROWS))
            count, examples = 0, []
            for number, cells in records:
                if not any(cell is not None for cell in cells):
                    continue
                count += 1
                if len(examples) < 2:
                    examples.append(row_result(number, cells))
            sheets.append({"sheet": sheet.title, "populated_rows": count,
                           "preview": examples, "limited": (sheet.max_row or MAX_ROWS) >= MAX_ROWS})
        return {"workbook": workbook, "sheets": sheets, "more_sheets": len(book.worksheets) > len(sheets)}


def rows(book, sheet: str, start: int, end: int):
    if sheet not in {worksheet.title for worksheet in book.worksheets}:
        raise ValueError("Worksheet not found. Use list_sheets.")
    worksheet = book[sheet]
    return enumerate(worksheet.iter_rows(min_row=start, max_row=end, max_col=MAX_COLUMNS,
                                         values_only=True), start)


def row_result(number, cells):
    cells = list(cells)
    while cells and cells[-1] is None:
        cells.pop()
    return {"row": number, "values": [
        str(value) if isinstance(value, (date, time, timedelta)) else
        value[:100] if isinstance(value, str) else value for value in cells
    ]}


def read_rows(workbook: Name, sheet: Name, start_row: Annotated[int, Field(ge=1, le=MAX_ROWS)] = 1,
              limit: Limit = 3) -> dict:
    """اقرأ صفوفاً من ورقة إكسل بدءاً برقم صف محدّد."""
    with open_local(workbook) as book:
        records = [row_result(number, cells) for number, cells in
                   rows(book, sheet, start_row, min(start_row + limit - 1, MAX_ROWS)) if any(
                       cell is not None for cell in cells)]
    return {"rows": records}


def search_rows(workbook: Name, sheet: Name, query: Annotated[str, Field(min_length=1, max_length=100)],
                limit: Limit = 3) -> dict:
    """ابحث عن نص أو رقم في ورقة إكسل وأرجع الصفوف المطابقة."""
    term = query.strip().casefold()
    if not term:
        raise ValueError("Enter a search term.")
    with open_local(workbook) as book:
        records = rows(book, sheet, 1, MAX_ROWS)
        first = next(records, (1, ()))
        matches = ((number, cells) for number, cells in chain((first,), records)
                   if any(cell is not None and term in str(cell).casefold() for cell in cells))
        return {"first_row": row_result(*first)["values"],
                "rows": [row_result(number, cells) for number, cells in islice(matches, limit)]}


if __name__ == "__main__":
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("excel")
    for function in (list_workbooks, list_sheets, read_rows, search_rows, preview_workbook):
        server.add_tool(function)
    server.run(transport="stdio")
