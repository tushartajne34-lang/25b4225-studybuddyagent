# Study Buddy — Multi-Agent RAG Study Assistant

A multi-agent study assistant: two LangGraph agents, backed by retrieval-augmented
generation (RAG) over your own course PDFs, with retrieval served through a real
Model Context Protocol (MCP) server.

- **Study Advisor** — answers your doubts and tells you which topics to focus on.
- **Question Generator** — writes new practice questions matching your past papers.

A router inspects each message and dispatches it to the right agent. Both agents
pull grounding context from the same MCP `search_course_material` tool, backed by
a FAISS vector index built locally from your PDFs.

## Orchestration architecture

The orchestration layer is a **LangGraph `StateGraph`**. Each message enters at
`START`, a conditional edge (`agents.route`) decides which agent handles it, the
chosen agent node runs, and the result flows to `END`.

```
your message
   │
   ▼
START ──► router (agents.route)
            │
   ┌────────┴─────────────────────────────┐
   │ contains "practice/quiz/question/…"?  │
   └────────┬───────────────────┬──────────┘
          yes                   no
            ▼                     ▼
   Question Generator        Study Advisor      ← the two agent nodes
            │                     │
            └─────────┬───────────┘
                      ▼
        MCP tool: search_course_material         ← retrieval over MCP (stdio)
        (served by mcp_server.py, FastMCP)
                      │
                      ▼
        FAISS index over your PDFs  ──►  answer  ──► END
```

**How the routing decision is made:** `agents.route` does keyword matching on the
latest message. If it contains any of `practice, quiz, question, mcq, problem,
exercise, test me`, it goes to the Question Generator; otherwise the Study Advisor.

**How you know which agent ran:** each agent prints a line when it runs, e.g.
`→ routed to: Study Advisor`, right before its answer. So every response tells you
which of the two agents produced it.

## Files

| File            | Role                                                        |
|-----------------|-------------------------------------------------------------|
| `config.py`     | Paths, provider/model, RAG settings — all in one place      |
| `build_index.py`| Builds the FAISS index from `course_pdfs/`                   |
| `mcp_server.py` | MCP server exposing `search_course_material`                |
| `agents.py`     | The two agents + the router                                 |
| `graph.py`      | Connects to MCP and wires the LangGraph `StateGraph`        |
| `main.py`       | Interactive chat loop                                        |

## Setup

1. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv venv
   source venv/bin/activate        # on Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Choose an LLM provider and add your key:
   ```bash
   cp .env.example .env
   ```
   Then edit `.env`. Two free options:
   - **Groq** (recommended, no card): set `LLM_PROVIDER=groq` and add a key from
     https://console.groq.com/keys
   - **Gemini**: set `LLM_PROVIDER=gemini` and add a key from
     https://aistudio.google.com/apikey
     (Note: new Gemini keys may show a `limit: 0` free-tier quota — if so, use Groq.)
3. Add your PDFs (notes, handouts, past papers) to `course_pdfs/`, then build the
   index:
   ```bash
   python build_index.py
   ```
4. Chat:
   ```bash
   python main.py
   ```

Example session:
```
you > I don't understand Laplace transforms, what should I focus on?
  → routed to: Study Advisor
buddy > ...

you > give me 3 practice questions on Laplace transforms
  → routed to: Question Generator
buddy > ...
```

## Switching the LLM provider

Provider and model are controlled entirely by `.env` — no code edits:

| `.env` setting                    | Effect                                  |
|-----------------------------------|-----------------------------------------|
| `LLM_PROVIDER=groq`               | Use Groq (default model `openai/gpt-oss-20b`) |
| `LLM_PROVIDER=gemini`             | Use Gemini (default model `gemini-2.0-flash`) |
| `LLM_MODEL=<name>`                | Override the model for either provider  |

## Notes

- Course PDFs and the index are **gitignored** — they are your copyrighted
  material. The repo ships only code; anyone (including future-you on another
  machine) supplies their own PDFs and rebuilds the index locally.
- Embeddings run **locally** (`all-MiniLM-L6-v2`) — free, no API cost. Only the
  LLM calls hit your chosen provider.
- Secrets live only in `.env`, which is gitignored and never published.

## Tech

LangChain · LangGraph · MCP (FastMCP) · FAISS · HuggingFace embeddings · Groq / Gemini
