# PROJECT: AGENTIC RAG MEDICAL ASSISTANT
# DESCRIPTION: A medical information assistant with three tools:
# 1. Age Calculator
# 2. Local Health Document Retriever
# 3. Web Search

import re
from datetime import date, datetime
from pathlib import Path

from ddgs import DDGS
from dotenv import dotenv_values
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq


# ---------------------------------------------------------------------
# 1. PROJECT CONFIGURATION AND DOCUMENT LOADING
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
DOCUMENT_PATH = BASE_DIR / "document" / "health_guide.txt"

if not ENV_PATH.is_file():
    raise FileNotFoundError(
        f".env file was not found at: {ENV_PATH}\n"
        "Create a .env file in the same folder as rag_build.py."
    )

config = dotenv_values(ENV_PATH)
GROQ_API_KEY = (config.get("GROQ_API_KEY") or "").strip()

if not GROQ_API_KEY or "your_actual" in GROQ_API_KEY.lower():
    raise ValueError(
        "GROQ_API_KEY is missing or still a placeholder in .env. "
        "Add your real Groq API key. Do not share it publicly."
    )

if not DOCUMENT_PATH.is_file():
    raise FileNotFoundError(
        f"Health guide was not found: {DOCUMENT_PATH}\n"
        "Check that health_guide.txt is inside the document folder."
    )

with DOCUMENT_PATH.open("r", encoding="utf-8") as document_file:
    health_document = document_file.read()

if not health_document.strip():
    raise ValueError(
        "health_guide.txt is empty. Add the health-guide content.")


def split_into_chunks(text, chunk_size=180):
    """Split text into chunks containing up to chunk_size words."""
    words = text.split()
    return [
        " ".join(words[index:index + chunk_size])
        for index in range(0, len(words), chunk_size)
    ]


# ---------------------------------------------------------------------
# 2. TOOL ONE: AGE CALCULATOR
# ---------------------------------------------------------------------

@tool
def age_calculator(date_of_birth: str) -> str:
    """Calculate age from a date of birth supplied in YYYY-MM-DD format."""
    try:
        birth_date = datetime.strptime(date_of_birth, "%Y-%m-%d").date()
        today = date.today()

        if birth_date > today:
            return "The date of birth cannot be in the future."

        age = today.year - birth_date.year

        if (today.month, today.day) < (birth_date.month, birth_date.day):
            age -= 1

        return f"The person's age is {age} years."

    except ValueError:
        return "Invalid date. Please provide the date in YYYY-MM-DD format."


# ---------------------------------------------------------------------
# 3. TOOL TWO: LOCAL DOCUMENT RETRIEVER
# ---------------------------------------------------------------------

@tool
def document_retriever(question: str) -> str:
    """Find relevant information in the local document/health_guide.txt file."""
    chunks = split_into_chunks(health_document)

    stop_words = {
        "what", "is", "the", "a", "an", "of", "in", "to",
        "and", "for", "how", "are", "on", "with", "from",
        "who", "when", "where", "why"
    }

    query_words = {
        word.lower()
        for word in re.findall(r"\b\w+\b", question)
        if word.lower() not in stop_words
    }

    ranked_chunks = []

    for chunk in chunks:
        chunk_words = set(re.findall(r"\b\w+\b", chunk.lower()))
        relevance_score = len(query_words.intersection(chunk_words))

        if relevance_score > 0:
            ranked_chunks.append((relevance_score, chunk))

    ranked_chunks.sort(key=lambda result: result[0], reverse=True)

    if not ranked_chunks:
        return "No relevant information was found in the local health guide."

    return "\n\n".join(
        chunk for score, chunk in ranked_chunks[:3]
    )


# ---------------------------------------------------------------------
# 4. TOOL THREE: WEB SEARCH
# ---------------------------------------------------------------------

@tool
def web_search(query: str) -> str:
    """Search the internet for medical and public-health information."""
    try:
        search_results = DDGS(timeout=20).text(
            query,
            max_results=5,
            backend="bing"
        )

        if not search_results:
            return "The web search returned no results."

        formatted_results = []

        for result in search_results:
            title = result.get("title", "Title unavailable")
            link = result.get("href", "Link unavailable")
            description = result.get("body", "Description unavailable")

            formatted_results.append(
                f"Title: {title}\n"
                f"Link: {link}\n"
                f"Information: {description}"
            )

        return "\n\n".join(formatted_results)

    except Exception as error:
        return (
            "Web search is currently unavailable because of a network or "
            f"search-provider error: {error}"
        )


# ---------------------------------------------------------------------
# 5. LANGUAGE MODEL AND AGENT
# ---------------------------------------------------------------------

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=GROQ_API_KEY,
    temperature=0
)

tools = [
    age_calculator,
    document_retriever,
    web_search
]

medical_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="""
You are an Agentic RAG Medical Assistant.

Tool-selection instructions:
- Use age_calculator when the user asks for an age calculation and provides
  a date of birth.
- Use document_retriever when the user asks about information that may be
  contained in the local health guide.
- Use web_search when the user asks for current medical or public-health
  information.
- Use more than one tool when the question genuinely requires it.

Accuracy and safety:
- Do not invent medical facts, recommendations, medicine doses, schedules,
  age groups, or guideline statements.
- For information from the local health guide, base the answer on the
  retrieved text.
- For web information, identify the source title and URL returned by the
  search tool where possible.
- Search-result snippets may be incomplete. State when a detail cannot be
  confirmed from the available results.
- Do not call a recommendation the latest unless the retrieved source
  provides evidence of its date.
- Do not diagnose a patient or prescribe medication.
- Encourage consultation with a qualified health professional for personal
  medical decisions and urgent symptoms.
- If web search fails, clearly tell the user it was unavailable.
"""
)


def ask_medical_assistant(question: str) -> str:
    """Pass a question to the agent and return its final response."""
    result = medical_agent.invoke(
        {"messages": [{"role": "user", "content": question}]}
    )
    return result["messages"][-1].content


# ---------------------------------------------------------------------
# 6. BASIC TOOL CHECKS
# ---------------------------------------------------------------------

def run_basic_tests():
    """Run simple checks to confirm the tools are available."""
    print("\nRunning basic tool checks...")

    age_result = age_calculator.invoke(
        {"date_of_birth": "1990-03-04"}
    )
    print("\nAge calculator:")
    print(age_result)

    document_result = document_retriever.invoke(
        {"question": "What is the WHO definition of health?"}
    )
    print("\nDocument retriever:")
    print(document_result[:700])

    print("\nWeb search tool:")
    print("Available. A live search will run when the agent selects this tool.")

    print("\nBasic tool checks completed.")


# ---------------------------------------------------------------------
# 7. INTERACTIVE ASSISTANT
# ---------------------------------------------------------------------

def main():
    print("=" * 65)
    print("AGENTIC RAG MEDICAL ASSISTANT")
    print("=" * 65)
    print("The assistant has three tools:")
    print("1. Age Calculator")
    print("2. Local Health Document Retriever")
    print("3. Web Search")
    print("\nThe agent selects a tool based on the user's question.")
    print("Type 'exit' or 'quit' to close the assistant.")
    print("This tool provides general information, not medical diagnosis.\n")

    while True:
        try:
            user_question = input("You: ").strip()

            if user_question.lower() in {"exit", "quit"}:
                print("Assistant: Goodbye.")
                break

            if not user_question:
                continue

            answer = ask_medical_assistant(user_question)
            print(f"\nAssistant: {answer}\n")

        except KeyboardInterrupt:
            print("\nAssistant: Session ended.")
            break

        except Exception as error:
            print(
                f"\nAn error occurred while processing the question: {error}\n")


if __name__ == "__main__":
    print("Configuration and health document loaded successfully.")
    print("Agentic RAG Medical Assistant initialized.")
    run_basic_tests()
    main()
