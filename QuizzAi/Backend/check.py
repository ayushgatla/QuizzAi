import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


def check_groq():
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

    if not api_key or "YOUR_" in api_key:
        raise ValueError("Set GROQ_API_KEY in QuizzAi/Backend/.env before running check.py")

    llm = ChatGroq(model=model, api_key=api_key, temperature=0)
    resp = llm.invoke("Reply with 'Groq OK' and nothing else.")
    print("Model:", model)
    print("Response:", resp.content)


if __name__ == "__main__":
    check_groq()
