
import chromadb

from src.embeddings import load_embedding_model, generate_embeddings


def load_vector_collection(
    persist_directory="data/chroma_db",
    collection_name="university_regulations"
):
    """
    Connect to the persistent ChromaDB collection.
    """

    client = chromadb.PersistentClient(
        path=persist_directory
    )

    collection = client.get_collection(
        name=collection_name
    )

    return collection


def retrieve_relevant_chunks(
    query,
    model,
    collection,
    top_k=5
):
    """
    Retrieve the most relevant chunks for a user query.
    """

    # Convert the user's question into an embedding
    query_embedding = generate_embeddings(
        [query],
        model
    )[0]

    # Search for similar chunks in ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    return results


if __name__ == "__main__":

    model = load_embedding_model()
    collection = load_vector_collection()

    query = "What are the rules for transferring credits?"

    results = retrieve_relevant_chunks(
        query=query,
        model=model,
        collection=collection,
        top_k=5
    )

    print("\nRETRIEVAL RESULTS")
    print("-------------------------")

    for i in range(len(results["documents"][0])):

        print(f"\nResult {i + 1}")
        print(f"Source: {results['metadatas'][0][i]['source']}")
        print(f"Page: {results['metadatas'][0][i]['page']}")
        print(f"Distance: {results['distances'][0][i]:.4f}")
        print(f"Text: {results['documents'][0][i][:500]}")
