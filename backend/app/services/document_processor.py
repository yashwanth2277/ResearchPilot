
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from bs4 import BeautifulSoup
from docx import Document as WordDocument
from openpyxl import load_workbook
from pptx import Presentation
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
    ".markdown",
    ".xlsx",
    ".csv",
    ".docx",
    ".pptx",
    ".html",
    ".htm",
    ".json",
    ".xml",
}


def _section(
    text: str,
    page_number: int | None = None,
    source_location: str | None = None,
) -> dict:
    text = text.strip()

    return {
        "text": text,
        "page_number": page_number,
        "source_location": source_location,
    }


def extract_text(file_path: str) -> list[dict]:
    """
    Extract text from supported document formats.

    Returns sections containing:
    - text
    - page_number (PDF pages only)
    - source_location (page, sheet, slide, etc.)
    """
    path = Path(file_path)
    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {extension}")

    # PDF
    if extension == ".pdf":
        reader = PdfReader(file_path)
        sections = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            if text.strip():
                sections.append(
                    _section(
                        text,
                        page_number=page_number,
                        source_location=f"Page {page_number}",
                    )
                )

        return sections

    # Plain text and Markdown
    if extension in {".txt", ".md", ".markdown"}:
        text = path.read_text(encoding="utf-8-sig")

        if not text.strip():
            return []

        return [_section(text)]

    # Excel workbook
    if extension == ".xlsx":
        workbook = load_workbook(
            file_path,
            read_only=True,
            data_only=True,
        )
        sections = []

        try:
            for worksheet in workbook.worksheets:
                rows = []

                for row_number, row in enumerate(
                    worksheet.iter_rows(values_only=True),
                    start=1,
                ):
                    values = [
                        str(value).strip()
                        for value in row
                        if value is not None and str(value).strip()
                    ]

                    if values:
                        rows.append(
                            f"Row {row_number}: " + " | ".join(values)
                        )

                if rows:
                    sections.append(
                        _section(
                            "\n".join(rows),
                            source_location=f"Sheet: {worksheet.title}",
                        )
                    )
        finally:
            workbook.close()

        return sections

    # CSV
    if extension == ".csv":
        sections = []

        with path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            reader = csv.reader(file)

            for row_number, row in enumerate(reader, start=1):
                values = [
                    value.strip()
                    for value in row
                    if value.strip()
                ]

                if values:
                    sections.append(
                        _section(
                            f"Row {row_number}: " + " | ".join(values),
                            source_location=f"CSV row {row_number}",
                        )
                    )

        return sections

    # Word document
    if extension == ".docx":
        document = WordDocument(file_path)
        content = []

        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                content.append(paragraph.text.strip())

        for table_number, table in enumerate(
            document.tables,
            start=1,
        ):
            content.append(f"Table {table_number}:")

            for row_number, row in enumerate(
                table.rows,
                start=1,
            ):
                values = [
                    cell.text.strip()
                    for cell in row.cells
                    if cell.text.strip()
                ]

                if values:
                    content.append(
                        f"Row {row_number}: " + " | ".join(values)
                    )

        if not content:
            return []

        return [_section("\n".join(content))]

    # PowerPoint presentation
    if extension == ".pptx":
        presentation = Presentation(file_path)
        sections = []

        for slide_number, slide in enumerate(
            presentation.slides,
            start=1,
        ):
            content = []

            for shape in slide.shapes:
                if shape.has_text_frame:
                    text = shape.text.strip()

                    if text:
                        content.append(text)

                if shape.has_table:
                    for row in shape.table.rows:
                        values = [
                            cell.text.strip()
                            for cell in row.cells
                            if cell.text.strip()
                        ]

                        if values:
                            content.append(" | ".join(values))

            if content:
                sections.append(
                    _section(
                        "\n".join(content),
                        source_location=f"Slide {slide_number}",
                    )
                )

        return sections

    # HTML
    if extension in {".html", ".htm"}:
        html = path.read_text(encoding="utf-8-sig")
        soup = BeautifulSoup(html, "html.parser")

        for element in soup(
            ["script", "style", "noscript"]
        ):
            element.decompose()

        text = soup.get_text(separator="\n", strip=True)

        if not text:
            return []

        return [_section(text)]

    # JSON
    if extension == ".json":
        content = json.loads(
            path.read_text(encoding="utf-8-sig")
        )

        text = json.dumps(
            content,
            ensure_ascii=False,
            indent=2,
        )

        return [_section(text)] if text.strip() else []

    # XML
    if extension == ".xml":
        root = ET.fromstring(
            path.read_text(encoding="utf-8-sig")
        )

        text = "\n".join(
            value.strip()
            for value in root.itertext()
            if value.strip()
        )

        return [_section(text)] if text.strip() else []

    return []
