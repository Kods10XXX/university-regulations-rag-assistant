
from src.embeddings import load_embedding_model
from src.retriever import load_vector_collection, retrieve_relevant_chunks


def evaluate_retrieval():

    questions = [
        "What are the Recognition of Prior Learning (RPL) rules?",
        "What are the rules for transferring credits?",
        "What happens when a student fails a module?",
        "What are the rules for interruptions of study?",
        "What are the enrolment regulations?"
    ]

    print("\nRETRIEVAL EVALUATION")
    print("=" * 60)

    model = load_embedding_model()
    collection = load_vector_collection()

    for index, question in enumerate(questions, start=1):

        print(f"\nTEST {index}")
        print("-" * 60)
        print(f"Question: {question}")

        results = retrieve_relevant_chunks(
            question,
            model,
            collection,
            top_k=2
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for rank, (document, metadata, distance) in enumerate(
            zip(documents, metadatas, distances),
            start=1
        ):

            print(f"\nResult {rank}")
            print(f"Page: {metadata.get('page', 'Unknown')}")
            print(f"Cosine distance: {distance:.4f}")
            print(f"Content: {document[:400]}...")

        print("\n" + "=" * 60)


if __name__ == "__main__":
    evaluate_retrieval()
