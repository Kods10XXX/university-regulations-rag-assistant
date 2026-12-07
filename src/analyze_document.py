
from src.document_loader import extract_text_from_pdf

pdf_path = "data/pdfs/university_regulations.pdf"

documents = extract_text_from_pdf(pdf_path)

# Calculate the number of characters on each page
page_lengths = [len(doc["text"]) for doc in documents]

print("DOCUMENT ANALYSIS")
print("-------------------------")

print(f"Total pages with text: {len(documents)}")
print(f"Total characters: {sum(page_lengths)}")
print(f"Average characters per page: {sum(page_lengths) / len(page_lengths):.2f}")
print(f"Shortest page: {min(page_lengths)} characters")
print(f"Longest page: {max(page_lengths)} characters")

# Display the 5 shortest pages
print("\n5 SHORTEST PAGES")
for doc in sorted(documents, key=lambda x: len(x["text"]))[:5]:
    print(
        f"Page {doc['metadata']['page']}: "
        f"{len(doc['text'])} characters"
    )

# Display the 5 longest pages
print("\n5 LONGEST PAGES")
for doc in sorted(documents, key=lambda x: len(x["text"]), reverse=True)[:5]:
    print(
        f"Page {doc['metadata']['page']}: "
        f"{len(doc['text'])} characters"
    )
