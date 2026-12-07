
from src.retriever import (
    load_vector_collection,
    retrieve_relevant_chunks
)

from src.embeddings import load_embedding_model
from src.llm import generate_answer


def build_context(results):
    """
    Build the context from retrieved document chunks.
    """

    context_parts = []

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    for i, document in enumerate(documents):

        metadata = metadatas[i]

        source = metadata["source"]
        page = metadata["page"]

        context_parts.append(
            f"""
            Source: {source}
            Page: {page}

            Content:
            {document}
            """
        )

    return "\n\n".join(context_parts)


def generate_rag_response(
    question,
    model,
    collection,
    top_k=5
):
    """
    Retrieve relevant passages and generate
    an answer grounded in the documents.
    """

    # 1. Retrieve relevant chunks
    results = retrieve_relevant_chunks(
        query=question,
        model=model,
        collection=collection,
        top_k=top_k
    )

    # 2. Build context
    context = build_context(results)

    # 3. Construct the prompt
    prompt = f"""
    You are a university regulations assistant.

    Answer the user's question using ONLY the
    information provided in the context below.

    Instructions:
    - Do not invent information.
    - If the context does not contain the answer,
      clearly say that you cannot find the answer
      in the provided regulations.
    - Explain the answer clearly and accurately.
    - Cite the source page numbers when possible.

    CONTEXT:
    {context}

    USER QUESTION:
    {question}

    ANSWER:
    """

    # 4. Generate the answer
    answer = generate_answer(prompt)

    # 5. Extract source information
    sources = []

    for metadata in results["metadatas"][0]:

        source_info = {
            "source": metadata["source"],
            "page": metadata["page"]
        }

        if source_info not in sources:
            sources.append(source_info)

    return {
    "question": question,
    "answer": answer,
    "sources": sources,
    "retrieved_chunks": [
        {
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        }
        for i in range(len(results["documents"][0]))
    ]
}


if __name__ == "__main__":

    print("Loading embedding model...")

    model = load_embedding_model()

    print("Connecting to ChromaDB...")

    collection = load_vector_collection()

    question = (
         "What are the Recognition of Prior Learning (RPL) rules and credit transfer limits?"
    )

    print("\nGenerating RAG response...")

    response = generate_rag_response(
        question=question,
        model=model,
        collection=collection,
        top_k=2
    )

    print("\nRAG RESPONSE")

    print("\nQuestion:")
    print(response["question"])

    print("\nAnswer:")
    print(response["answer"])

    print("\nSources:")

    for source in response["sources"]:
        print(
            f"- {source['source']}, "
            f"Page {source['page']}"
        )
    print("\nRETRIEVED CHUNKS")
    print("-------------------------")

    for chunk in response["retrieved_chunks"]:

        print(f"\nPage: {chunk['metadata']['page']}")
        print(f"Distance: {chunk['distance']:.4f}")
        print(f"Content: {chunk['text'][:300]}...")
