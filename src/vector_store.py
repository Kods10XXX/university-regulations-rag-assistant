
import chromadb
from src.document_loader import extract_text_from_pdf
from src.text_chunker import create_document_chunks
from src.embeddings import load_embedding_model, generate_embeddings


def store_embeddings(
    chunks,
    embeddings,
    persist_directory="data/chroma_db",
    collection_name="university_regulations"
):
    """Recreate the collection and store the latest embeddings."""

    if len(chunks) != len(embeddings):
        raise ValueError("Number of chunks and embeddings must match.")

    client = chromadb.PersistentClient(path=persist_directory)

    # Remove the previous collection to avoid stale records.
    try:
        client.delete_collection(name=collection_name)
        print("Previous collection deleted.")
    except Exception as error:
        if "does not exist" not in str(error).lower():
            raise

    # Create a fresh collection.
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    ids = [f"chunk_{i}" for i in range(len(chunks))]
    documents = [chunk["text"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings.tolist()
    )

    print("\nCHROMADB STORAGE RESULTS")
    print("-------------------------")
    print(f"Collection name: {collection_name}")
    print(f"Stored chunks: {collection.count()}")
    print(f"Database location: {persist_directory}")

    return collection



if __name__ == "__main__":

    # 1. Extract PDF content
    pdf_path = "data/pdfs/university_regulations.pdf"
    documents = extract_text_from_pdf(pdf_path)

    # 2. Create chunks
    chunks = create_document_chunks(documents)

    # 3. Extract chunk texts
    texts = [chunk["text"] for chunk in chunks]

    # 4. Load embedding model
    model = load_embedding_model()

    # 5. Generate embeddings
    embeddings = generate_embeddings(texts, model)

    # 6. Store everything in ChromaDB
    collection = store_embeddings(chunks, embeddings)
