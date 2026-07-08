"""Interactive chat loop for the Study Buddy.

    python main.py

Type a doubt and the Study Advisor answers. Ask for "practice questions on X"
and the Question Generator takes over. Type 'quit' to exit.
"""
import asyncio
import os
import sys

from dotenv import load_dotenv

import config
from graph import build_graph

load_dotenv()  # pulls GOOGLE_API_KEY from a .env file if present


async def chat() -> None:
    required_key = "GROQ_API_KEY" if config.LLM_PROVIDER.lower() == "groq" else "GOOGLE_API_KEY"
    if not os.getenv(required_key):
        sys.exit(f"{required_key} is not set. Add it to your .env file.")
    if not config.INDEX_DIR.exists():
        sys.exit("No index found. Add PDFs to course_pdfs/ and run: python build_index.py")

    graph = await build_graph()
    print("Study Buddy ready. Ask a doubt, or request practice questions. Type 'quit' to exit.\n")

    while True:
        try:
            user = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user.lower() in {"quit", "exit", "q"}:
            break
        if not user:
            continue

        result = await graph.ainvoke({"messages": [{"role": "user", "content": user}]})
        print(f"\nbuddy > {result['messages'][-1].content}\n")


if __name__ == "__main__":
    asyncio.run(chat())
