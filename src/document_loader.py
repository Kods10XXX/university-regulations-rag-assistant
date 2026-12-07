
import pymupdf
from pathlib import Path
import re


def extract_text_from_pdf(pdf_path):
    documents = []

    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf):
            text = page.get_text("text")

            # Remove empty lines and normalize whitespace
            lines = [line.strip() for line in text.splitlines()]
            lines = [line for line in lines if line]
            text = "\n".join(lines)

            if text:
                documents.append({
                    "text": text,
                    "metadata": {
                        "source": Path(pdf_path).name,
                        "page": page_number + 1
                    }
                })

    return documents


if __name__ == "__main__":

    pdf_path = "data/pdfs/university_regulations.pdf"

    documents = extract_text_from_pdf(pdf_path)

    print(f"Number of pages extracted: {len(documents)}")

    print("\nFirst page preview:\n")
    print(documents[0]["text"][:1000])
    """
    Extract text from a PDF document page by page.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        A list of dictionaries containing page text and metadata.
    """