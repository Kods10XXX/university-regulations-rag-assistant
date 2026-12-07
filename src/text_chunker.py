
import re

from src.document_loader import extract_text_from_pdf


SECTION_PATTERN = re.compile(
    r"(?m)^[ \t]*(?P<number>\d+(?:\.\d+)+)\.?(?=[ \t]*(?:\r?$|\s))"
)

DOCUMENT_HEADER = "Handbook of Academic Regulations 2026"


def clean_page_text(text):
    """Remove repeated document headers and printed page numbers."""

    lines = text.splitlines()

    while lines and not lines[0].strip():
        lines.pop(0)

    if lines and lines[0].strip() == DOCUMENT_HEADER:
        lines.pop(0)

    if lines and re.fullmatch(r"\d{1,3}", lines[0].strip()):
        lines.pop(0)

    return "\n".join(lines).strip()


def split_into_sentences(text):
    """
    Split at sentence boundaries.

    Requiring an uppercase letter after punctuation prevents
    splitting references such as 4.2.2 and 4.2.9.
    """

    return [
        sentence.strip()
        for sentence in re.split(
            r'(?<=[.!?])\s+(?=[A-Z“‘"(])',
            text.strip()
        )
        if sentence.strip()
    ]


def split_long_sentence(sentence, max_length):
    """Split a sentence that exceeds the available space at word boundaries."""

    words = sentence.split()
    pieces = []
    current = ""

    for word in words:
        candidate = f"{current} {word}".strip()

        if len(candidate) <= max_length:
            current = candidate
        else:
            if current:
                pieces.append(current)

            current = word

    if current:
        pieces.append(current)

    return pieces


def get_overlap(text, overlap):
    """Get a word-aligned suffix from the previous chunk."""

    if overlap <= 0:
        return ""

    suffix = text[-overlap:]

    if " " in suffix:
        suffix = suffix.split(" ", 1)[1]

    return suffix.strip()


def chunk_content(
    text,
    chunk_size=700,
    overlap=100,
    first_prefix="",
    continuation_prefix=""
):
    """Create sentence-aware chunks with a character limit and overlap."""

    sentences = split_into_sentences(text)

    if not sentences:
        return []

    # Reserve space for the continuation label.
    available_length = chunk_size - len(continuation_prefix)

    if available_length <= 0:
        raise ValueError("Continuation prefix is too long")

    units = []

    for sentence in sentences:
        if len(sentence) > available_length:
            units.extend(
                split_long_sentence(sentence, available_length)
            )
        else:
            units.append(sentence)

    chunks = []
    current_body = ""
    current_prefix = first_prefix

    for unit in units:

        candidate_body = (
            f"{current_body} {unit}".strip()
            if current_body
            else unit
        )

        if len(current_prefix) + len(candidate_body) <= chunk_size:
            current_body = candidate_body
            continue

        if current_body:
            chunks.append(current_prefix + current_body)

        current_prefix = continuation_prefix

        overlap_text = get_overlap(current_body, overlap)

        if overlap_text:
            proposed_prefix = continuation_prefix + overlap_text + " "

            if len(proposed_prefix) + len(unit) <= chunk_size:
                current_prefix = proposed_prefix

        current_body = unit

    if current_body:
        chunks.append(current_prefix + current_body)

    return chunks


def split_text(text, chunk_size=700, overlap=100):
    """Split one PDF page into section-aware chunks."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap value")

    text = clean_page_text(text)

    if not text:
        return []

    matches = []

    for match in SECTION_PATTERN.finditer(text):
        number = match.group("number")
        line_end = text.find("\n", match.end())

        if line_end == -1:
            line_end = len(text)

        remainder = text[match.end():line_end].strip()

        # Two-level numbers followed by a title are headings.
        # Two-level numbers alone are treated as regulations.
        if len(number.split(".")) >= 3 or not remainder:
            matches.append(match)

    # Pages without numbered regulations.
    if not matches:

        paragraphs = [
            paragraph.strip()
            for paragraph in re.split(r"\n\s*\n", text)
            if paragraph.strip()
        ]

        chunks = []

        for paragraph in paragraphs:
            if len(paragraph) <= chunk_size:
                chunks.append(paragraph)
            else:
                chunks.extend(
                    chunk_content(
                        paragraph,
                        chunk_size=chunk_size,
                        overlap=overlap,
                        continuation_prefix="Text (continued): "
                    )
                )

        return chunks

    chunks = []

    # Keep introductory headings with the first regulation.
    prefix = text[:matches[0].start()].strip()

    for index, match in enumerate(matches):

        section_number = match.group("number")

        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        )

        body = text[match.end():end].strip()

        heading = f"{section_number}."

        if index == 0 and prefix:
            heading = prefix + "\n" + heading

        complete_section = (
            f"{heading} {body}".strip()
        )

        if len(complete_section) <= chunk_size:
            chunks.append(complete_section)

        else:
            chunks.extend(
                chunk_content(
                    body,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    first_prefix=heading + " ",
                    continuation_prefix=(
                        f"{section_number} (continued): "
                    )
                )
            )

    return chunks


def create_document_chunks(documents, chunk_size=700, overlap=100):
    """Create chunks for all PDF pages and preserve their metadata."""

    all_chunks = []

    for document in documents:

        text_chunks = split_text(
            document["text"],
            chunk_size=chunk_size,
            overlap=overlap
        )

        for chunk_id, chunk_text in enumerate(text_chunks):

            all_chunks.append({
                "text": chunk_text,
                "metadata": {
                    **document["metadata"],
                    "chunk_id": chunk_id
                }
            })

    return all_chunks


if __name__ == "__main__":

    pdf_path = "data/pdfs/university_regulations.pdf"

    documents = extract_text_from_pdf(pdf_path)
    chunks = create_document_chunks(documents)

    print("CHUNKING RESULTS")
    print("-------------------------")
    print(f"Original pages: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")

    if chunks:

        lengths = [len(chunk["text"]) for chunk in chunks]

        print(f"Average chunk length: {sum(lengths) / len(lengths):.2f}")
        print(f"Shortest chunk: {min(lengths)}")
        print(f"Longest chunk: {max(lengths)}")

        oversized = [
            chunk for chunk in chunks
            if len(chunk["text"]) > 700
        ]

        short_chunks = [
            chunk for chunk in chunks
            if len(chunk["text"].strip()) < 20
        ]

        print(f"Chunks exceeding 700 characters: {len(oversized)}")
        print(f"Chunks shorter than 20 characters: {len(short_chunks)}")

        for chunk in short_chunks:
            print(
                f"Page {chunk['metadata']['page']}: "
                f"{repr(chunk['text'])}"
            )

        # Inspect the multi-level numbering on PDF page 94.
        print("\nPAGE 94 — GENERATED CHUNKS")
        print("-------------------------")

        for chunk in chunks:
            if chunk["metadata"]["page"] == 94:
                print(
                    f"\nLength: {len(chunk['text'])}"
                    f"\n{chunk['text']}"
                )
                print("-" * 60)
