
import json

from app.services.document_processor import extract_text

from openpyxl import Workbook
from docx import Document
from pptx import Presentation
from pptx.util import Inches

from pypdf import PdfWriter



def test_extract_txt(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("ResearchPilot test document", encoding="utf-8")

    sections = extract_text(str(file_path))

    assert len(sections) == 1
    assert sections[0]["text"] == "ResearchPilot test document"


def test_extract_markdown(tmp_path):
    file_path = tmp_path / "sample.md"
    file_path.write_text("# ResearchPilot\n\nDocument ingestion", encoding="utf-8")

    sections = extract_text(str(file_path))

    assert "ResearchPilot" in sections[0]["text"]
    assert "Document ingestion" in sections[0]["text"]


def test_extract_json(tmp_path):
    file_path = tmp_path / "sample.json"
    file_path.write_text(
        json.dumps({"project": "ResearchPilot", "status": "testing"}),
        encoding="utf-8",
    )

    sections = extract_text(str(file_path))

    assert "ResearchPilot" in sections[0]["text"]
    assert "testing" in sections[0]["text"]


def test_extract_html(tmp_path):
    file_path = tmp_path / "sample.html"
    file_path.write_text(
        "<html><body><h1>ResearchPilot</h1>"
        "<script>ignore this</script>"
        "<p>HTML ingestion</p></body></html>",
        encoding="utf-8",
    )

    sections = extract_text(str(file_path))

    assert "ResearchPilot" in sections[0]["text"]
    assert "HTML ingestion" in sections[0]["text"]
    assert "ignore this" not in sections[0]["text"]


def test_extract_csv(tmp_path):
    file_path = tmp_path / "sample.csv"
    file_path.write_text(
        "name,status\nResearchPilot,testing\n",
        encoding="utf-8",
    )

    sections = extract_text(str(file_path))

    assert len(sections) == 2
    assert "ResearchPilot" in sections[1]["text"]
    assert sections[1]["source_location"] == "CSV row 2"


def test_extract_pdf(tmp_path):
    file_path = tmp_path / "sample.pdf"

    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)

    # A blank PDF has no extractable text.
    with file_path.open("wb") as file:
        writer.write(file)

    sections = extract_text(str(file_path))

    assert sections == []


def test_extract_xlsx(tmp_path):
    file_path = tmp_path / "sample.xlsx"

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Research"

    worksheet.append(["Project", "Status"])
    worksheet.append(["ResearchPilot", "Testing"])

    workbook.save(file_path)

    sections = extract_text(str(file_path))

    assert len(sections) == 1
    assert "ResearchPilot" in sections[0]["text"]
    assert sections[0]["source_location"] == "Sheet: Research"


def test_extract_docx(tmp_path):
    file_path = tmp_path / "sample.docx"

    document = Document()
    document.add_paragraph("ResearchPilot Word document")

    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Project"
    table.cell(0, 1).text = "ResearchPilot"

    document.save(file_path)

    sections = extract_text(str(file_path))

    assert len(sections) == 1
    assert "ResearchPilot Word document" in sections[0]["text"]
    assert "ResearchPilot" in sections[0]["text"]


def test_extract_pptx(tmp_path):
    file_path = tmp_path / "sample.pptx"

    presentation = Presentation()
    slide = presentation.slides.add_slide(
        presentation.slide_layouts[6]
    )

    textbox = slide.shapes.add_textbox(
        Inches(1),
        Inches(1),
        Inches(5),
        Inches(1),
    )
    textbox.text = "ResearchPilot presentation"

    presentation.save(file_path)

    sections = extract_text(str(file_path))

    assert len(sections) == 1
    assert "ResearchPilot presentation" in sections[0]["text"]
    assert sections[0]["source_location"] == "Slide 1"
