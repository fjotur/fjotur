"""Reading the text out of a file handed in for a batch: one way of reading for each kind of file.

A file gives one piece of work, or, for a table (CSV, a spreadsheet), one per row. What cannot be read is said, with
why, and is not guessed at: a scanned PDF gives no text, and is not read by sight here.
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Protocol
from xml.etree import ElementTree

MOST_BYTES = 50 * 2**20  # a file larger than this is not opened (an archive may unpack into far more)
MOST_UNPACKED = 200 * 2**20  # what the parts of a Word file or a spreadsheet may unpack into, all together


@dataclass(frozen=True)
class Piece:
    """One piece of work read out of a file: its text, and where in the file it came from ("row 3", "" for the
    whole file)."""

    text: str
    where: str = ""


class Unreadable(Exception):
    """The file gives no text to work on; the message says why, for the person who handed it in."""


class Reader(Protocol):
    def read(self, data: bytes) -> list[Piece]:
        """The pieces of work in a file's bytes; ``Unreadable`` if it gives none."""
        ...


def _text(data: bytes) -> str:
    """UTF-8 (with its mark or without), UTF-16 with its mark, or else Big5 (cp950): what older files and the CSV that
    Excel saves in Taiwan are in."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            pass
    for encoding in ("utf-8-sig", "cp950"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise Unreadable("the text is not in UTF-8, UTF-16 or Big5; save it as UTF-8 and hand it in again")


class PlainText:
    """Text and Markdown: the whole file is one piece."""

    def read(self, data: bytes) -> list[Piece]:
        text = _text(data).strip()
        if not text:
            raise Unreadable("the file is empty")
        return [Piece(text)]


def _rows(header: list[str], rows: Iterable[list[str]], where: Callable[[int], str]) -> list[Piece]:
    """A table, one piece a row: each a line "column: value" for every column that has a value."""
    names = [name.strip() or f"column {n + 1}" for n, name in enumerate(header)]
    pieces = []
    for n, row in enumerate(rows):
        lines = [f"{names[i] if i < len(names) else f'column {i + 1}'}: {value.strip()}"
                 for i, value in enumerate(row) if value and value.strip()]
        if lines:
            pieces.append(Piece("\n".join(lines), where(n)))
    if not pieces:
        raise Unreadable("the table has no rows under its first one (which is read as the columns' names)")
    return pieces


class Table:
    """CSV: the first row names the columns, and every row after it is a piece."""

    def read(self, data: bytes) -> list[Piece]:
        text = _text(data)
        try:
            dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        rows = list(csv.reader(io.StringIO(text), dialect))
        if not rows:
            raise Unreadable("the file is empty")
        return _rows(rows[0], rows[1:], lambda n: f"row {n + 2}")


def _archive(data: bytes, what: str) -> zipfile.ZipFile:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise Unreadable(f"this is not a {what} file (it does not open as one)") from None
    if sum(info.file_size for info in archive.infolist()) > MOST_UNPACKED:
        raise Unreadable(f"the {what} file unpacks into more than {MOST_UNPACKED // 2**20} MB")
    return archive


def _xml(archive: zipfile.ZipFile, name: str, what: str) -> ElementTree.Element:
    try:
        return ElementTree.fromstring(archive.read(name))
    except KeyError:
        raise Unreadable(f"the {what} file has no {name}") from None
    except ElementTree.ParseError:
        raise Unreadable(f"the {what} file's {name} is damaged") from None


W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class Word:
    """A Word file (.docx): the text of its paragraphs and of its tables' cells, in order, as one piece."""

    def read(self, data: bytes) -> list[Piece]:
        body = _xml(_archive(data, "Word"), "word/document.xml", "Word")
        paragraphs = []
        for paragraph in body.iter(f"{W}p"):
            parts = []
            for node in paragraph.iter():
                if node.tag == f"{W}t" and node.text:
                    parts.append(node.text)
                elif node.tag == f"{W}tab":
                    parts.append("\t")
                elif node.tag in (f"{W}br", f"{W}cr"):
                    parts.append("\n")
            paragraphs.append("".join(parts))
        text = "\n".join(paragraphs).strip()
        if not text:
            raise Unreadable("the Word file has no text (it may hold only pictures)")
        return [Piece(text)]


S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def _column(reference: str) -> int:
    """The column of a cell's reference ("C7" → 2), from 0."""
    letters = re.match(r"[A-Z]+", reference or "")
    number = 0
    for letter in letters.group(0) if letters else "A":
        number = number * 26 + ord(letter) - ord("A") + 1
    return number - 1


class Spreadsheet:
    """A spreadsheet (.xlsx): its first sheet, as a table (``Table``). Values are as the file stores them: a date is
    the spreadsheet's day number, a formula its last computed value."""

    def read(self, data: bytes) -> list[Piece]:
        archive = _archive(data, "spreadsheet")
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            for item in _xml(archive, "xl/sharedStrings.xml", "spreadsheet").iter(f"{S}si"):
                shared.append("".join(t.text or "" for t in item.iter(f"{S}t")))
        sheet = _xml(archive, self._first_sheet(archive), "spreadsheet")
        rows = []
        for row in sheet.iter(f"{S}row"):
            values: dict[int, str] = {}
            for cell in row.iter(f"{S}c"):
                kind, found = cell.get("t"), cell.find(f"{S}v")
                if kind == "inlineStr":
                    text = "".join(t.text or "" for t in cell.iter(f"{S}t"))
                elif found is None or found.text is None:
                    continue
                elif kind == "s":
                    index = int(found.text)
                    text = shared[index] if 0 <= index < len(shared) else ""
                else:
                    text = found.text
                values[_column(cell.get("r", ""))] = text
            rows.append([values.get(i, "") for i in range(max(values) + 1)] if values else [])
        rows = [row for row in rows if any(value.strip() for value in row)]
        if not rows:
            raise Unreadable("the spreadsheet's first sheet is empty")
        return _rows(rows[0], rows[1:], lambda n: f"row {n + 2}")

    @staticmethod
    def _first_sheet(archive: zipfile.ZipFile) -> str:
        """The first sheet as the workbook lists it (not necessarily sheet1.xml)."""
        book = _xml(archive, "xl/workbook.xml", "spreadsheet")
        first = next(book.iter(f"{S}sheet"), None)
        if first is None:
            raise Unreadable("the spreadsheet has no sheets")
        links = _xml(archive, "xl/_rels/workbook.xml.rels", "spreadsheet")
        target = next((link.get("Target") for link in links if link.get("Id") == first.get(f"{R}id")), None)
        if not target:
            raise Unreadable("the spreadsheet does not say where its first sheet is")
        return target.lstrip("/") if target.startswith("/") else f"xl/{target}"


MOST_PAGES = 2000


class Pdf:
    """A PDF: the text of all its pages, as one piece, read with PDFium (which reads Chinese fonts as they are written;
    pypdf gave look-alike radicals for some characters). Pages with no text (pictures, scans) are said in where it came
    from; a PDF with none at all gives nothing, since text in pictures is not read here."""

    def read(self, data: bytes) -> list[Piece]:
        try:
            import pypdfium2
        except ImportError:
            raise Unreadable("PDF files are not read on this machine: it lacks pypdfium2, which the driver installs") from None
        try:
            document = pypdfium2.PdfDocument(data)
        except pypdfium2.PdfiumError:
            raise Unreadable("the PDF is damaged, or locked with a password") from None
        try:
            if len(document) > MOST_PAGES:
                raise Unreadable(f"the PDF has more than {MOST_PAGES} pages")
            pages = []
            for page in document:
                text = page.get_textpage().get_text_range().replace("\r\n", "\n").replace("\r", "\n")
                pages.append("\n".join(line.rstrip() for line in text.split("\n")).strip())
        finally:
            document.close()
        blank = sum(1 for text in pages if len(text) < 2)
        if blank == len(pages):
            raise Unreadable("the PDF has no text in it: it may be scanned, and text in pictures is not read")
        text = "\n\n".join(text for text in pages if text)
        return [Piece(text, f"{blank} of {len(pages)} pages had no text" if blank else "")]


READERS: dict[str, Reader] = {".txt": PlainText(), ".md": PlainText(), ".markdown": PlainText(), ".csv": Table(),
                              ".docx": Word(), ".xlsx": Spreadsheet(), ".pdf": Pdf()}


def read(name: str, data: bytes, readers: dict[str, Reader] = READERS) -> list[Piece]:
    """The pieces of work in a file, by the reader for its kind (its name's ending); ``Unreadable`` if none."""
    if len(data) > MOST_BYTES:
        raise Unreadable(f"the file is larger than {MOST_BYTES // 2**20} MB")
    ending = ("." + name.rsplit(".", 1)[-1].lower()) if "." in name else ""
    reader = readers.get(ending)
    if reader is None:
        kinds = ", ".join(sorted(readers))
        raise Unreadable(f"files ending in {ending or '(nothing)'} are not read here; these are: {kinds}")
    return reader.read(data)
