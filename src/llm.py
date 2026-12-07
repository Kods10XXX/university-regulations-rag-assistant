
import ollama


MODEL_NAME = "qwen2.5:1.5b"


def generate_answer(prompt, model_name=MODEL_NAME):
    """
    Generate an answer using a local Ollama model.
    """

    response = ollama.chat(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0.2
        }
    )

    return response["message"]["content"]


if __name__ == "__main__":

    prompt = """
    Explain what a university credit transfer is
    in simple terms.
    """

    answer = generate_answer(prompt)

    print("\nLLM RESPONSE")
    print(answer)
