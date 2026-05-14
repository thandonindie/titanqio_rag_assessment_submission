from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor


OUT = Path("docs/design_document.docx")


def set_run(run, size: float = 10.5, bold: bool = False, color: str = "111827") -> None:
    run.font.name = "Arial"
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)


def add_heading(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(14)
    paragraph.paragraph_format.space_after = Pt(5)
    run = paragraph.add_run(text)
    set_run(run, size=14, bold=True, color="134E4A")


def add_bullets(document: Document, items: list[str]) -> None:
    for item in items:
        paragraph = document.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.space_after = Pt(3)
        run = paragraph.add_run(item)
        set_run(run)


def main() -> None:
    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.9)
    section.right_margin = Inches(0.9)

    styles = document.styles
    styles["Normal"].font.name = "Arial"
    styles["Normal"].font.size = Pt(10.5)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    title_run = title.add_run("TitanQIO RAG Assistant")
    set_run(title_run, size=24, bold=True, color="0F766E")

    subtitle = document.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(12)
    subtitle_run = subtitle.add_run("Short design document for the AI Engineer technical assessment")
    set_run(subtitle_run, size=11, color="4B5563")

    callout = document.add_paragraph()
    callout.paragraph_format.left_indent = Inches(0.15)
    callout.paragraph_format.right_indent = Inches(0.15)
    callout.paragraph_format.space_after = Pt(12)
    run = callout.add_run(
        "Objective: Build a natural-language assistant that answers only from the mandatory "
        "TitanQIO dataset using retrieval, embeddings, vector search, and grounded generation."
    )
    set_run(run, size=10.5, bold=True, color="134E4A")

    add_heading(document, "Architecture")
    paragraph = document.add_paragraph()
    paragraph.add_run(
        "The pipeline has five stages: dataset ingestion, chunking, embedding, vector retrieval, "
        "and grounded answer generation. The dataset is loaded from data/titanqio_dataset.json. "
        "Because the supplied records are short and semantically focused, each JSON record is used "
        "as one retrievable chunk."
    )

    add_heading(document, "Implementation")
    add_bullets(
        document,
        [
            "Ingestion: rag/data_loader.py loads the supplied JSON and creates document chunks.",
            "Embeddings: rag/embeddings.py creates deterministic normalized hashed vectors for local execution.",
            "Vector search: rag/vector_store.py ranks chunks with cosine similarity plus lexical overlap.",
            "Generation: rag/generator.py answers from retrieved context and includes the source title.",
            "Interface: cli.py runs the required demo queries and prints retrieved context before each answer.",
        ],
    )

    add_heading(document, "Grounding and Hallucination Controls")
    document.add_paragraph(
        "The assistant retrieves evidence before generating an answer, passes only retrieved context into "
        "the generator, cites the source title, and refuses to answer when no sufficiently relevant chunk is "
        "found. The included tests validate both required query retrieval and the refusal path."
    )

    add_heading(document, "Required Query Coverage")
    add_bullets(
        document,
        [
            "What does TitanQIO specialise in?",
            "How does TitanQIO use RAG?",
            "What technologies are commonly used?",
            "What are the main use cases of TitanQIO systems?",
            "Describe a possible business scenario where this system is used.",
        ],
    )

    add_heading(document, "Trade-offs")
    document.add_paragraph(
        "The local embedding model is dependency-free and repeatable, which is useful for a short assessment. "
        "It is not as semantically powerful as a production neural embedding model. The in-memory vector store "
        "is simple and inspectable, but a managed vector database would be needed for enterprise scale."
    )

    add_heading(document, "Production Improvements")
    document.add_paragraph(
        "For production, I would use Azure OpenAI or OpenAI embeddings, a managed vector database, token-aware "
        "chunking with overlap, document-level permissions, secrets management, monitoring, retrieval evaluation, "
        "hallucination checks, CI, and containerized deployment."
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    document.save(OUT)


if __name__ == "__main__":
    main()
