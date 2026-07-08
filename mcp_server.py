"""MCP server exposing course-material retrieval as a tool.

This is a real MCP server (FastMCP over stdio), not a wrapper. It loads the
FAISS index once at startup and serves a `search_course_material` tool that the
agents call over the MCP protocol.

Run standalone to sanity-check it:

    python mcp_server.py

(The agents launch it automatically as a subprocess via graph.py.)
"""
from mcp.server.fastmcp import FastMCP
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

import config

mcp = FastMCP("course-materials")

# Loaded once when the server process starts.
_embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
_vectorstore = FAISS.load_local(
    str(config.INDEX_DIR),
    _embeddings,
    # Safe here: we are loading an index file we generated ourselves.
    allow_dangerous_deserialization=True,
)


@mcp.tool()
def search_course_material(query: str, top_k: int = 4) -> str:
    """Search the student's uploaded course PDFs (notes, handouts, PYQs) for
    passages relevant to the query. Returns the most relevant chunks with their
    source file names."""
    results = _vectorstore.similarity_search(query, k=top_k)
    if not results:
        return "No relevant course material found."
    return "\n\n---\n\n".join(
        f"[Source: {r.metadata.get('source', 'unknown')}]\n{r.page_content}"
        for r in results
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
