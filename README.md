# Customer Support AI Agent

Student demo using sample policies and fictional orders. It answers policy questions with source filenames, looks up demo order status, and pauses refund requests until a human approves or rejects them. The refund action is simulated and never contacts a payment provider.

## Requirements

- Python 3.10 or newer
- Ollama running locally with `llama3.2` and `nomic-embed-text`

## Run locally

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2
ollama pull nomic-embed-text
copy .env.example .env   # Windows; use cp on macOS/Linux
python -m app.ingest
streamlit run ui.py
```

The sample policy is `data/policies.md`. Add PDFs to `data/`; ingestion accepts PDFs, Markdown, and text. Run ingestion again after changing documents. Chroma is stored locally in ignored `chroma_db/`.

## API

Start with `uvicorn app.api:app --reload`. Open `/docs` for interactive API docs. `POST /chat` takes `{"question":"Where is order 101?","thread_id":"demo-1"}`. A refund returns `approval_required`; then call `POST /approval` with the same thread ID and `{"approved":true}` (or false).

## Deploy to Streamlit Community Cloud

The default local setup uses Ollama. Cloud apps cannot reach Ollama on your laptop, so this project also supports OpenRouter's free model router and FastEmbed embeddings. FAQ documents are indexed automatically on the first question.

1. Create an OpenRouter account and API key. Select free models only; free models have request limits and availability can change.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with the GitHub account that owns this repo.
3. Create an app from `AkarshDubey911/customer-support-ai-agent`, branch `main`, entrypoint `ui.py`.
4. In Advanced settings → Secrets, add:

   ```toml
   LLM_PROVIDER = "openrouter"
   EMBEDDING_PROVIDER = "fastembed"
   OPENROUTER_API_KEY = "paste-your-key-here"
   OPENROUTER_MODEL = "openrouter/free"
   ```

5. Deploy and try a policy question, an unknown question, order 101, and both refund choices.

Keep the API key in Streamlit Secrets; never commit it to GitHub. FAQ text and retrieved policy excerpts are sent to the selected OpenRouter free model. Local development still uses Ollama by default.

For a simple GitHub portfolio workflow:

1. Create a new empty GitHub repository and keep `.env`, `.venv/`, and `chroma_db/` out of commits.
2. From this folder run `git init`, `git add .`, `git commit -m "Build support agent demo"`, then add your repository as `origin` and push the `main` branch.
3. Connect the repository to a Python hosting service, set its start command to `streamlit run ui.py --server.address 0.0.0.0 --server.port $PORT`, and configure the model service and environment variables there.
4. Test FAQ, an unknown question, order 101, and both approval choices on the deployed URL.

## Safety and limitations

The router uses simple keyword rules; it is a learning demo, not a production customer support system. `MemorySaver` keeps approval state only in process memory, so pending approvals are lost on restart and do not work across multiple workers. Use a durable LangGraph checkpointer for a real deployment. The RAG relevance cutoff is a starting point and needs evaluation against your own documents.

## Evaluation questions

See `tests/questions.csv`. Fill in measured results after manually trying the questions. The example CSV is a small starter set; expand it to 20–30 questions before claiming evaluation results.


