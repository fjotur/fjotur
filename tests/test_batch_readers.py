"""Reading the text out of files handed in for a batch."""

import io
import zipfile

import pytest

from fjotur.batch.readers import MOST_BYTES, Piece, Unreadable, read

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
S = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'


def packed(parts):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, text in parts.items():
            archive.writestr(name, text)
    return out.getvalue()


def word(body):
    return packed({"word/document.xml": f'<w:document {W}><w:body>{body}</w:body></w:document>'})


def spreadsheet(rows, sheet="worksheets/sheet7.xml"):
    """``rows``: lists of cell XML; the workbook's first sheet is ``sheet`` (not sheet1.xml, as a reordered book has)."""
    data = "".join(f"<row>{''.join(cells)}</row>" for cells in rows)
    return packed({
        "xl/workbook.xml": f'<workbook {S} {R}><sheets><sheet name="A" sheetId="1" r:id="rId9"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                                      f'<Relationship Id="rId9" Target="{sheet}"/></Relationships>',
        "xl/sharedStrings.xml": f'<sst {S}><si><t>甲方</t></si><si><t>金額</t></si><si><t>王小明</t></si>'
                                '<si><r><t>李</t></r><r><t>大華</t></r></si></sst>',
        f"xl/{sheet}": f'<worksheet {S}><sheetData>{data}</sheetData></worksheet>',
    })


def test_plain_text_and_markdown_are_one_piece_each_and_other_encodings_are_said_not_guessed():
    assert read("a.txt", "合約\n第一條".encode()) == [Piece("合約\n第一條")]
    assert read("a.MD", "﻿# 標題\n".encode()) == [Piece("# 標題")]  # the mark of UTF-8 is not text
    assert read("a.txt", "表".encode("utf-16")) == [Piece("表")]
    assert read("old.txt", "合約書".encode("cp950")) == [Piece("合約書")]  # Big5, as older files and Excel's CSV here are
    assert read("excel.csv", "甲方,金額\n王小明,100\n".encode("cp950")) == [Piece("甲方: 王小明\n金額: 100", "row 2")]
    with pytest.raises(Unreadable, match="UTF-8"):
        read("a.txt", b"\xff\xfe\x00\xd8" + b"\x81\xff\xfe")  # marked as UTF-16, and broken; not Big5 either
    with pytest.raises(Unreadable, match="empty"):
        read("a.txt", b"  \n")


def test_a_csv_is_a_piece_a_row_each_naming_its_columns():
    pieces = read("list.csv", "甲方,金額,備註\n王小明,100,\n,,\n李大華,200,急\n".encode())
    assert pieces == [Piece("甲方: 王小明\n金額: 100", "row 2"), Piece("甲方: 李大華\n金額: 200\n備註: 急", "row 4")]
    assert read("semi.csv", b"a;b\n1;2\n") == [Piece("a: 1\nb: 2", "row 2")]
    with pytest.raises(Unreadable, match="no rows"):
        read("head.csv", b"a,b\n")


def test_a_word_file_gives_its_paragraphs_and_table_cells_in_order():
    body = ('<w:p><w:r><w:t>甲方:</w:t></w:r><w:r><w:t xml:space="preserve"> 王小明</w:t></w:r></w:p>'
            '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>金額</w:t><w:tab/><w:t>100</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
            '<w:p><w:r><w:t>第一行</w:t><w:br/><w:t>第二行</w:t></w:r></w:p>')
    assert read("c.docx", word(body)) == [Piece("甲方: 王小明\n金額\t100\n第一行\n第二行")]
    tracked = '<w:p><w:r><w:t>付款</w:t></w:r><w:del><w:r><w:delText>三十</w:delText></w:r></w:del><w:r><w:t>六十天</w:t></w:r></w:p>'
    assert read("tracked.docx", word(tracked)) == [Piece("付款六十天")]  # a deletion still tracked is not text
    with pytest.raises(Unreadable, match="no text"):
        read("pictures.docx", word("<w:p/>"))
    with pytest.raises(Unreadable, match="not a Word file"):
        read("fake.docx", b"plain bytes")


def test_a_spreadsheet_is_its_first_sheet_a_piece_a_row():
    rows = [['<c r="A1" t="s"><v>0</v></c>', '<c r="C1" t="s"><v>1</v></c>'],     # a gap: column B has no name
            ['<c r="A2" t="s"><v>2</v></c>', '<c r="B2"><v>x</v></c>', '<c r="C2"><v>100</v></c>'],
            [],
            ['<c r="A4" t="s"><v>3</v></c>', '<c r="C4" t="inlineStr"><is><t>兩百</t></is></c>']]
    assert read("book.xlsx", spreadsheet(rows)) == [
        Piece("甲方: 王小明\ncolumn 2: x\n金額: 100", "row 2"), Piece("甲方: 李大華\n金額: 兩百", "row 3")]
    with pytest.raises(Unreadable, match="empty"):
        read("empty.xlsx", spreadsheet([]))


def test_what_is_not_read_here_is_said_with_what_is():
    with pytest.raises(Unreadable, match=r"\.pages.*\.csv"):
        read("notes.pages", b"x")
    with pytest.raises(Unreadable, match="larger than"):
        read("big.txt", b"x" * (MOST_BYTES + 1))
    bomb = packed({"word/document.xml": "0" * (201 * 2**20)})
    with pytest.raises(Unreadable, match="unpacks into more"):
        read("bomb.docx", bomb)


def test_a_pdf_gives_its_text_as_written_and_a_pdf_of_pictures_gives_none():
    import pathlib

    pytest.importorskip("pypdfium2")
    contract = (pathlib.Path(__file__).parent / "data_contract_zh.pdf").read_bytes()  # printed from text by macOS
    [piece] = read("contract.pdf", contract)
    assert piece.where == "" and piece.text.splitlines()[:3] == ["租賃契約書", "甲方：王小明（出租人）", "乙方：李大華（承租人）"]
    assert "每月新台幣貳萬伍仟元整" in piece.text  # not the look-alike radicals (⽅, ⼩, ⼈) another reader gave

    import pypdfium2

    blank = pypdfium2.PdfDocument.new()
    blank.new_page(595, 842)
    out = io.BytesIO()
    blank.save(out)
    with pytest.raises(Unreadable, match="may be scanned"):
        read("scan.pdf", out.getvalue())
    with pytest.raises(Unreadable, match="damaged"):
        read("broken.pdf", b"%PDF-1.7 nothing")
