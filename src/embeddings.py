
from sentence_transformers import SentenceTransformer
from src.document_loader import extract_text_from_pdf
from src.text_chunker import create_document_chunks

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model(): #Load the Sentence Transformer embedding model.
    
    model = SentenceTransformer(MODEL_NAME)
    return model


def generate_embeddings(texts, model):
    
    #Convert a list of text chunks into numerical embeddings.

    #Args:   texts: List of text strings.  model: Loaded SentenceTransformer model.

    #Returns: NumPy array containing the embeddings.
    
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings






if __name__ == "__main__":

    # Step 1: Load and extract the PDF
    pdf_path = "data/pdfs/university_regulations.pdf"
    documents = extract_text_from_pdf(pdf_path)

    # Step 2: Create document chunks
    chunks = create_document_chunks(documents)

    # Step 3: Extract chunk texts
    texts = [chunk["text"] for chunk in chunks]

    # Step 4: Load embedding model
    model = load_embedding_model()

    # Step 5: Generate embeddings
    embeddings = generate_embeddings(texts, model)

    print("\nFULL DOCUMENT EMBEDDING RESULTS")
    print("-------------------------")
    print(f"Number of chunks: {len(texts)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Vector dimension: {embeddings.shape[1]}")

