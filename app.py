
import re
import streamlit as st

from src.embeddings import load_embedding_model
from src.retriever import load_vector_collection, retrieve_relevant_chunks
from src.llm import generate_answer


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="University Document Assistant",
    page_icon="📚",
    layout="centered"
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .block-container {
        max-width: 900px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .welcome-box {
        background-color: #f0f4fa;
        padding: 22px;
        border-radius: 12px;
        margin: 20px 0;
    }

    .welcome-box h3 {
        margin-top: 0;
    }

    .welcome-box p {
        margin-bottom: 5px;
    }

    [data-testid="stChatMessage"] {
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD RESOURCES
# --------------------------------------------------

@st.cache_resource
def load_resources():
    embedding_model = load_embedding_model()
    collection = load_vector_collection()
    return embedding_model, collection


embedding_model, collection = load_resources()


# --------------------------------------------------
# INTENT HANDLING
# --------------------------------------------------

def get_special_response(question):
    """
    Handle greetings and general questions about the assistant
    without querying the university document.
    """

    text = question.lower().strip()
    text = re.sub(r"[!.?,]+$", "", text)

    # Greetings
    greetings = [
        r"hi",
        r"hello",
        r"hey",
        r"good morning",
        r"good afternoon",
        r"good evening",
        r"hi there",
        r"hello there"
    ]

    if any(re.fullmatch(pattern, text) for pattern in greetings):
        return (
            "Hello! Welcome to the University Document Assistant. "
            "I'm here to help you understand the Academic Regulations 2026. "
            "Feel free to ask me a question about admissions, credits, "
            "assessments, or other university regulations."
        )

    # Questions about the assistant itself
    assistant_questions = [
        "what can you do",
        "what do you do",
        "how do you work",
        "how does this assistant work",
        "how does the assistant work",
        "how do you respond",
        "how does it respond",
        "how do you answer",
        "how do you generate answers",
        "how are answers generated",
        "how should i use this",
        "what is this assistant",
        "tell me about yourself"
    ]

    if any(phrase in text for phrase in assistant_questions):
        return (
            "I'm a document-based university regulations assistant. "
            "You can ask me questions about the Academic Regulations 2026.\n\n"
            "Here's how I work:\n\n"
            "1. I convert your question into a numerical representation "
            "using an embedding model.\n"
            "2. I search for relevant passages in the university document "
            "using ChromaDB.\n"
            "3. I send the retrieved passages to a local language model "
            "called Qwen2.5.\n"
            "4. I generate an answer based on the retrieved information "
            "and display the source pages.\n\n"
            "You can start by asking: "
            "'What are the rules for transferring credits?'"
        )

    # Appreciation and conversation endings
    if text in ["thanks", "thank you", "thank you very much"]:
        return "You're welcome! Feel free to ask another question about the regulations."

    if text in ["bye", "goodbye", "see you"]:
        return "Goodbye! I hope I was helpful. Feel free to come back whenever you need help."

    return None


# --------------------------------------------------
# GENERATE RAG ANSWER
# --------------------------------------------------

def answer_regulation_question(question):

    results = retrieve_relevant_chunks(
        question,
        embedding_model,
        collection,
        top_k=2
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    if not documents:
        return (
            "I couldn't find relevant information in the university "
            "regulations to answer this question."
        ), []

    context_parts = []
    sources = []

    for document, metadata in zip(documents, metadatas):

        page = metadata.get("page", "Unknown")

        context_parts.append(
            f"Page {page}:\n{document}"
        )

        sources.append({
            "page": page,
            "content": document
        })

    context = "\n\n".join(context_parts)

    prompt = f"""
You are a university regulations assistant.

Your task is to answer questions about the Academic Regulations 2026.

Instructions:
- Answer using only the information provided in the context.
- Do not invent facts or rules.
- If the context does not contain enough information, say so clearly.
- If the question is unrelated to university regulations, politely
  explain that you are specialized in this document.
- Keep your answer clear, helpful, and well structured.
- Mention relevant page numbers when possible.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    answer = generate_answer(prompt)

    return answer, sources


# --------------------------------------------------
# HEADER
# --------------------------------------------------

header_col, button_col = st.columns([5, 1])

with header_col:
    st.title("University Document Assistant")

with button_col:
    st.write("")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.caption(
    "Your assistant for exploring the Academic Regulations 2026."
)

with st.sidebar:
    st.title("About")
    st.write(
        "This application uses Retrieval-Augmented Generation (RAG) "
        "to answer questions based on university regulations."
    )

    st.divider()

    st.markdown("**Technologies**")
    st.write(
        "- Python\n"
        "- Sentence Transformers\n"
        "- ChromaDB\n"
        "- Ollama / Qwen2.5\n"
        "- Streamlit"
    )

    st.divider()

    st.caption(
        "Answers are generated from retrieved document passages. "
        "Always consult the official regulations for important decisions."
    )


# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# Welcome screen
if not st.session_state.messages:

    st.markdown("""
    <div class="welcome-box">
        <h3>Welcome! How can I help you?</h3>
        <p>
            Ask me anything about the Academic Regulations 2026.
            I'll search the document and provide an answer with
            its source passages.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**You can start with questions like:**")

    st.markdown("""
    - What are the rules for transferring credits?
    - What is Recognition of Prior Learning (RPL)?
    - What happens if a student fails a module?
    - What are the rules for interruptions of study?
    """)


# Display conversation history
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander(
                f"View sources ({len(message['sources'])})"
            ):

                for source in message["sources"]:

                    st.markdown(
                        f"**Page {source['page']}**"
                    )

                    st.write(source["content"])
                    st.divider()


# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

question = st.chat_input(
    "Ask a question about the university regulations..."
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        special_response = get_special_response(question)

        if special_response is not None:

            answer = special_response
            sources = []

            st.markdown(answer)

        else:

            with st.spinner(
                "Searching the regulations and preparing your answer..."
            ):

                try:
                    answer, sources = answer_regulation_question(question)

                    st.markdown(answer)

                    if sources:

                        with st.expander(
                            f"View sources ({len(sources)})"
                        ):

                            for source in sources:

                                st.markdown(
                                    f"**Page {source['page']}**"
                                )

                                st.write(source["content"])
                                st.divider()

                except Exception as error:

                    answer = (
                        "Sorry, something went wrong while processing "
                        "your question. Please try again."
                    )

                    sources = []

                    st.error(answer)
                    print(f"Application error: {error}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })
