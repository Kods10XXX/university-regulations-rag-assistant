
from src.text_chunker import split_text


def test_multilevel_regulation_number():
    text = (
        "3.6.3\n"
        "The University may require a student to interrupt.\n"
        "3.6.4\n"
        "The University must consider the student's interests."
    )

    chunks = split_text(text)

    assert len(chunks) == 2
    assert chunks[0].startswith("3.6.3")
    assert chunks[1].startswith("3.6.4")



def test_heading_is_attached_to_first_regulation():
    text = (
        "3.6. Interruptions\n"
        "3.6.1\n"
        "A student may request an interruption.\n"
        "3.6.2\n"
        "A student must obtain approval."
    )

    chunks = split_text(text)

    assert len(chunks) == 2
    assert chunks[0].startswith("3.6. Interruptions")
    assert "3.6.1" in chunks[0]
    assert chunks[1].startswith("3.6.2")



def test_paragraph_reference_is_not_section():
    text = (
        "3.6.6\n"
        "An interruption is not a substitute for deferral "
        "(see paragraphs 4.2.2 and 4.2.9)."
    )

    chunks = split_text(text)

    assert len(chunks) == 1
    assert "4.2.2 and 4.2.9" in chunks[0]


def test_chunk_size_limit():
    text = (
        "3.6.1\n"
        + ("The student must follow the university regulations. " * 40)
    )

    chunks = split_text(text, chunk_size=700, overlap=100)

    assert all(len(chunk) <= 700 for chunk in chunks)



def test_short_regulation_is_preserved():
    text = (
        "5.14\n"
        "Academic judgement cannot be questioned or overturned."
    )

    chunks = split_text(text)

    assert len(chunks) == 1
    assert "Academic judgement cannot be questioned or overturned." in chunks[0]


def test_long_regulation_has_continuation():
    text = (
        "3.6.1\n"
        + ("The student must follow the university regulations. " * 30)
    )

    chunks = split_text(text, chunk_size=300, overlap=50)

    assert len(chunks) > 1
    assert all(len(chunk) <= 300 for chunk in chunks)
    assert all("3.6.1" in chunk for chunk in chunks)



def test_two_level_heading_vs_regulation():
    text = (
        "3.6. Interruptions\n"
        "3.6.1\n"
        "A student may request an interruption.\n"
        "3.7\n"
        "A student must follow the withdrawal procedure."
    )

    chunks = split_text(text)

    # 3.6. is a heading, attached to regulation 3.6.1.
    assert any(
        chunk.startswith("3.6. Interruptions") and "3.6.1" in chunk
        for chunk in chunks
    )

    # 3.7 is a genuine two-level regulation, not a heading.
    assert any(
        chunk.startswith("3.7") and "withdrawal procedure" in chunk
        for chunk in chunks
    )
