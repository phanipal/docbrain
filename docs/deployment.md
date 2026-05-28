# Deployment

Three modes, ordered by complexity.

## Mode 1 — Local dev (no infrastructure)

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
streamlit run dashboard/app.py
```

The Streamlit dashboard imports `Pipeline` directly when `DOCBRAIN_API_URL` is unset. No Redis, no API server, no auth.

Good for: iterating on the pipeline, demoing on a laptop.

## Mode 2 — Local full stack

Requires Redis. Pick one:
- **Memurai** (native Windows, recommended): https://www.memurai.com/get-memurai
- **Docker**: `docker run -d -p 6379:6379 redis:7-alpine`
- **WSL**: `wsl -d Ubuntu -- sudo service redis-server start`

Then four terminals:

```bash
# Terminal 1: API
$env:DOCBRAIN_JWT_SECRET = "$(python -c 'import secrets; print(secrets.token_hex(32))')"
uvicorn src.api:app --reload --port 8000

# Terminal 2: worker
rq worker docbrain --url redis://localhost:6379/0

# Terminal 3: dashboard pointing at API
$env:DOCBRAIN_API_URL = "http://localhost:8000"
streamlit run dashboard/app.py
```

Auth flow:
1. Register at http://localhost:8000/docs (POST /auth/register)
2. Login (POST /auth/login) — returns JWT
3. Dashboard prompts for credentials, stores token in session

## Mode 3 — Docker Compose (full production stack)

```bash
docker compose up --build
```

Brings up: Redis + API + worker + dashboard, all containerized, sharing volumes.

- Dashboard: http://localhost:8501
- API: http://localhost:8000
- Swagger: http://localhost:8000/docs

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `DOCBRAIN_JWT_SECRET` | dev-only fallback | **Required for prod.** 64-char hex recommended |
| `DOCBRAIN_TOKEN_TTL_MIN` | 60 | Access token lifetime in minutes |
| `DOCBRAIN_DB_PATH` | `chroma_db` | ChromaDB persistent dir |
| `DOCBRAIN_UPLOAD_DIR` | `data/uploads` | Where API stores uploaded files |
| `DOCBRAIN_CLASSIFIER_PATH` | `models/classifier.joblib` | Trained classifier head |
| `DOCBRAIN_USER_DB` | `data/users.db` | SQLite user store |
| `REDIS_URL` | `redis://localhost:6379/0` | RQ broker |
| `DOCBRAIN_QUEUE` | `docbrain` | Queue name |
| `OPENAI_API_KEY` | unset | If set, QA uses OpenAI; otherwise Ollama |
| `DOCBRAIN_API_URL` | unset | If set, dashboard calls API; otherwise direct |

## LLM backends

**Ollama (default, local, free):**

```bash
# Install: https://ollama.com/download
ollama pull llama3.1:8b
ollama serve
```

**OpenAI (cloud, paid):**

```bash
$env:OPENAI_API_KEY = "sk-..."
```

`auto_backend()` picks OpenAI if the key is set, otherwise falls back to Ollama at `localhost:11434`.

## Production checklist

Before exposing to the open internet:

- [ ] Set `DOCBRAIN_JWT_SECRET` to a real random value (not the dev fallback)
- [ ] Tighten CORS in `src/api.py` to specific origins, not `*`
- [ ] Put nginx/Caddy in front of FastAPI with TLS
- [ ] Use managed Redis (or run with auth + persistence)
- [ ] Mount `models/`, `chroma_db/`, `data/users.db` as persistent volumes
- [ ] Enable rate limiting on `/auth/register` (it's open by default)
- [ ] Rotate `DOCBRAIN_JWT_SECRET` invalidates all live tokens — useful for forced logout