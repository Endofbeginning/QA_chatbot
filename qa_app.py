"""
CS 6030 - NLP Project
GPT-Style LLM Question Answering System
Author: Prince Gurung

Overview:
    This script demonstrates a Question Answering (QA) system built on top of
    a GPT-style Large Language Model (LLM) using the OpenAI API.

    A QA system takes two inputs:
        1. A context paragraph  -- background text the model can reference
        2. A natural language question -- what the user wants to know

    The model reads both and generates a natural language answer.

How it works:
    - We use OpenAI's Chat Completions API (gpt-4o-mini model)
    - We structure our input as a "prompt" that tells the model its role,
      gives it the context, and asks the question
    - The model returns a predicted answer token by token

Requirements:
    pip install openai python-dotenv

Setup:
    1. Create a .env file in the same folder as this script
    2. Add your OpenAI key:  OPENAI_API_KEY=your_key_here
    3. Run:  python qa_app.py
"""

# ── Imports ───────────────────────────────────────────────────────────────────

import os                        # Used to read environment variables (our API key)
from openai import OpenAI        # Official OpenAI Python SDK for calling the API
from dotenv import load_dotenv   # Reads key=value pairs from a .env file into os.environ


# ── Initialization ────────────────────────────────────────────────────────────

# load_dotenv() scans for a file named ".env" in the current directory and
# loads any variables defined there into the process environment.
# This lets us keep the API key out of the source code (for security).
load_dotenv()

# Create a single OpenAI client instance that will be reused for all API calls.
# os.getenv("OPENAI_API_KEY") reads the key we just loaded from .env.
# If the key is missing or incorrect, API calls will raise an AuthenticationError.
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ── Function: build_prompt ────────────────────────────────────────────────────

def build_prompt(context: str, question: str) -> str:
    """
    Constructs a structured prompt string for the QA task.

    Why do we need a prompt?
        GPT models are text-completion engines -- they continue whatever text
        you give them. By carefully formatting the prompt, we guide the model
        to behave like a QA assistant rather than a general chat bot.

    Prompt structure:
        - A brief instruction ("You are a helpful QA assistant...")
        - The context paragraph the model should use as its knowledge source
        - The user's question
        - The word "Answer:" at the end -- this signals the model to start
          generating the answer right after this cue

    Args:
        context  (str): A paragraph of background text for the model to reference.
        question (str): The natural language question to be answered.

    Returns:
        str: A fully formatted prompt ready to send to the API.
    """
    return (
        # Role instruction: tells the model how to behave
        f"You are a helpful question answering assistant. "
        f"Use the context below to answer the question as clearly and concisely as possible.\n\n"

        # Context section: the information the model should draw from
        f"Context:\n{context}\n\n"

        # Question + answer cue: the model fills in text after "Answer:"
        f"Question: {question}\n\n"
        f"Answer:"
    )


# ── Function: answer_question ─────────────────────────────────────────────────

def answer_question(context: str, question: str, temperature: float = 0.3, max_tokens: int = 300) -> str:
    """
    Sends a question + context to the GPT model and returns the generated answer.

    This function:
        1. Builds a structured prompt from the context and question
        2. Calls the OpenAI Chat Completions API
        3. Extracts and returns the model's answer text

    Key parameters explained:
        temperature:
            Controls how "creative" vs "focused" the model is.
            - 0.0 = fully deterministic (same answer every time)
            - 0.3 = slightly varied but still factual (good for QA)
            - 1.0 = highly creative and unpredictable
            For factual question answering, keep this low (0.2 - 0.4).

        max_tokens:
            Sets the maximum number of tokens (roughly words) in the response.
            - 1 token is roughly 0.75 words on average
            - 300 tokens is roughly a solid paragraph-length answer
            Increasing this allows longer answers but costs more API credits.

    Args:
        context     (str):   The background paragraph the model references.
        question    (str):   The user's natural language question.
        temperature (float): Randomness of the response (default: 0.3).
        max_tokens  (int):   Max length of the generated answer (default: 300).

    Returns:
        str: The model's plain-text answer.
    """

    # Step 1: Format the context + question into a structured prompt string
    prompt = build_prompt(context, question)

    # Step 2: Call the OpenAI Chat Completions API.
    # The "messages" list mimics a conversation. We send two messages:
    #   - "system": sets the overall behavior/persona of the assistant
    #   - "user":   the actual prompt containing context + question
    response = client.chat.completions.create(
        model="gpt-4o-mini",       # Fast, cost-effective GPT-4 class model
        temperature=temperature,   # Lower = more consistent, focused answers
        max_tokens=max_tokens,     # Cap on how long the answer can be
        messages=[
            # System message: instructs the model on its role before it sees the prompt
            {"role": "system", "content": "You are a knowledgeable and concise assistant."},

            # User message: the prompt we built above (context + question)
            {"role": "user", "content": prompt}
        ]
    )

    # Step 3: Extract the answer text from the API response object.
    # response.choices is a list of possible completions (we only request 1).
    # .message.content holds the model's raw text output.
    # .strip() removes any leading/trailing whitespace or newlines.
    answer = response.choices[0].message.content.strip()

    return answer


# ── Function: run_demo ────────────────────────────────────────────────────────

def run_demo():
    """
    Runs the QA system in two phases:
        1. Demo mode    -- automatically runs 3 pre-written examples
        2. Interactive  -- lets the user enter their own context and questions

    This function is the main entry point of the application.
    """

    # ── Pre-written demo examples ─────────────────────────────────────────────
    # Each example is a dict with a "context" and a "question".
    # These cover three different topics to show the model's range.
    examples = [
        {
            # Example 1: Explains what machine learning is
            "context": (
                "Machine learning is a subfield of artificial intelligence that focuses on "
                "building systems that learn from data. Instead of being explicitly programmed "
                "to perform a task, a machine learning model identifies patterns in training data "
                "and uses those patterns to make predictions or decisions on new data. Common "
                "applications include image recognition, spam detection, and recommendation systems."
            ),
            "question": "What is machine learning and what are some of its applications?"
        },
        {
            # Example 2: History and usage of the Python language
            "context": (
                "The Python programming language was created by Guido van Rossum and first released "
                "in 1991. Python is known for its simple, readable syntax and is widely used in "
                "data science, web development, automation, and artificial intelligence. It supports "
                "multiple programming paradigms including procedural, object-oriented, and functional "
                "programming."
            ),
            "question": "Who created Python and what is it commonly used for?"
        },
        {
            # Example 3: Impact of transformer models on NLP
            "context": (
                "Natural Language Processing (NLP) is a branch of AI that enables computers to "
                "understand, interpret, and generate human language. NLP powers many everyday "
                "technologies such as virtual assistants, translation services, chatbots, and "
                "text summarization tools. Transformer-based models like BERT and GPT have greatly "
                "advanced the performance of NLP systems in recent years."
            ),
            "question": "How have transformer models impacted NLP?"
        }
    ]

    # ── Demo mode ─────────────────────────────────────────────────────────────
    print("=" * 60)
    print("  GPT-Style Question Answering System -- Demo")
    print("  CS 6030 | Prince Gurung")
    print("=" * 60)

    # Loop through each pre-written example and print context, question, answer
    for i, example in enumerate(examples, start=1):
        print(f"\n--- Example {i} ---")

        # Print only the first 120 characters of context to keep output readable
        print(f"Context:\n  {example['context'][:120]}...")
        print(f"\nQuestion: {example['question']}")

        # Call the API and print the returned answer
        answer = answer_question(example["context"], example["question"])
        print(f"\nAnswer: {answer}")
        print()

    # ── Interactive mode ──────────────────────────────────────────────────────
    # After the demo, allow the user to type their own context and question.
    # The loop continues until the user types "quit".
    print("=" * 60)
    print("  Interactive Mode -- Type 'quit' to exit")
    print("=" * 60)

    while True:
        # Prompt user for a context paragraph (optional)
        print("\nEnter your context (or press Enter to skip):")
        context = input("> ").strip()

        # Allow the user to exit at any input prompt
        if context.lower() == "quit":
            break

        # If no context is given, tell the model to use its general knowledge
        if not context:
            context = "No context provided. Answer based on general knowledge."

        # Prompt user for their question
        print("Enter your question:")
        question = input("> ").strip()

        # Allow exit here too
        if question.lower() == "quit":
            break

        # Skip to the next iteration if the question is blank
        if not question:
            print("No question entered. Skipping.")
            continue

        # Send the context + question to the API and display the answer
        print("\nGenerating answer...")
        answer = answer_question(context, question)
        print(f"\nAnswer: {answer}")


# ── Entry point ───────────────────────────────────────────────────────────────

# This block ensures run_demo() is only called when the script is run directly
# (e.g., "python qa_app.py"), not when it is imported as a module by another script.
if __name__ == "__main__":
    run_demo()
    