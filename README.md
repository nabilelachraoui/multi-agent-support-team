# Multi-agent support team

I built this as my fifth agent project. One agent can answer a support question, but a small team does it better: each member does one job, and a supervisor hands the work around.

## The team

- **Supervisor.** Reads what the team has done so far and picks the next specialist. It is a simple router, not a model call, so it never misroutes.
- **Triage.** Works out what kind of problem it is (VPN, printer, password, wifi, other) and how urgent it is.
- **Research.** Searches the tickets and knowledge base articles. Same data as my RAG project: 6 tickets, 4 articles.
- **Response.** Writes the final answer using only what research found, and says which ticket or article it came from.

The flow is: supervisor, triage, supervisor, research, supervisor, response. If research finds nothing, the supervisor sends it back once with a broader query. If it still finds nothing, the response agent says so plainly instead of guessing.

## Stack

- LangGraph and LangChain for the team and the agents
- Ollama, running locally, for chat (llama3.1) and embeddings (nomic-embed-text)
- Chroma as the vector store, saved locally in `chroma_db`

Everything runs on my own machine. No API keys, no cloud.

## How to run it

Make sure Ollama is installed and running, then pull the embedding model:

```
ollama pull nomic-embed-text
```

Set up a virtual environment and install the dependencies:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Build the search index (do this once, and again if the tickets or articles change):

```
python build_index.py
```

Ask a question:

```
python team.py "How do I fix the VPN connection?"
```

You can leave the question out and it will ask the VPN question by default.

## What I learned

- How a supervisor routes work between agents by reading the shared state, and why a simple router beats a clever one when the routing must never fail.
- How agents share state: each specialist reads what the others wrote and adds its own piece.
- How a retry works: if the search finds nothing, the supervisor sends research back once with a broader query before giving up.
- That the same grounding rule still applies with four agents instead of one. The answer only ever comes from the search results.
