"""The two agents and the router.

Each agent is a LangGraph node: it retrieves relevant course material through
the MCP search tool, then prompts the LLM with that context. Keeping the node
functions here (separate from graph wiring) makes them easy to read and tweak.
"""
from langgraph.graph import MessagesState

import config


def _make_model():
    """Create the chat model for the configured provider.

    Set LLM_PROVIDER in your .env: "gemini" (default) or "groq". Groq is a good
    free alternative when Gemini's free tier is unavailable.
    """
    provider = config.LLM_PROVIDER.lower()
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=config.LLM_MODEL)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=config.LLM_MODEL)
    raise ValueError(f"Unknown LLM_PROVIDER: {provider!r}. Use 'gemini' or 'groq'.")


model = _make_model()

ADVISOR_PROMPT = (
    "You are a study advisor. You are given relevant course material and a "
    "student's question or doubt. Explain the concept clearly and simply, then "
    "tell them specifically which topics to focus on next. Ground your answer "
    "in the provided material; if it is thin, say so rather than inventing."
)

QUESTION_GEN_PROMPT = (
    "You are a practice-question generator. You are given the student's past "
    "questions (PYQs) and notes on a topic. Write new practice questions that "
    "match the same format, style, and difficulty as the PYQs. Provide answers "
    "or a marking scheme after the questions."
)

# Keywords that indicate the student wants practice questions rather than help.
_QUESTION_KEYWORDS = ("practice", "quiz", "question", "mcq", "problem", "exercise", "test me")


def _as_text(result) -> str:
    """Normalize an MCP tool result to plain text.

    Depending on the langchain-mcp-adapters version, a tool call returns either a
    plain string or a list of content blocks like [{"type": "text", "text": ...}].
    This flattens both to a clean string for the prompt.
    """
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        parts = []
        for item in result:
            if isinstance(item, dict):
                parts.append(item.get("text", str(item)))
            else:
                parts.append(getattr(item, "text", str(item)))
        return "\n".join(parts)
    return str(result)


def route(state: MessagesState) -> str:
    """Decide which agent handles the latest message."""
    last = state["messages"][-1].content.lower()
    if any(word in last for word in _QUESTION_KEYWORDS):
        return "question_generator"
    return "study_advisor"


def make_nodes(search_tool):
    """Build the two node functions bound to a given MCP search tool.

    They are async because MCP tool calls are async; the graph invokes them with
    `await`.
    """

    async def study_advisor(state: MessagesState):
        print("  → routed to: Study Advisor")
        query = state["messages"][-1].content
        context = _as_text(await search_tool.ainvoke({"query": query, "top_k": 4}))
        prompt = (
            f"{ADVISOR_PROMPT}\n\n"
            f"Relevant course material:\n{context}\n\n"
            f"Student question: {query}"
        )
        response = await model.ainvoke(prompt)
        return {"messages": [response]}

    async def question_generator(state: MessagesState):
        print("  → routed to: Question Generator")
        query = state["messages"][-1].content
        context = _as_text(await search_tool.ainvoke({"query": query, "top_k": 6}))
        prompt = (
            f"{QUESTION_GEN_PROMPT}\n\n"
            f"Relevant PYQs / notes:\n{context}\n\n"
            f"Topic requested: {query}"
        )
        response = await model.ainvoke(prompt)
        return {"messages": [response]}

    return study_advisor, question_generator
