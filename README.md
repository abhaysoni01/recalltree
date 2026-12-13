# RecallTree

Local-first chat history search with an inspectable semantic binary tree, exact and ranked keyword search, hybrid retrieval, and saved benchmark reports. The app starts with a bundled synthetic dataset and does not require an API key.

## Run on Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
npm install
# Terminal 1
uvicorn backend.main:app --reload
# Terminal 2
npm run dev
```

## Run on macOS Terminal

Install Python 3.11 or later and Node.js, then open Terminal in the project folder. Replace the example path with the location of your checkout:

```bash
cd "$HOME/Projects/fast-search"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm install
```

Start the backend in Terminal 1:

```bash
cd "$HOME/Projects/fast-search"
source .venv/bin/activate
python -m uvicorn backend.main:app --reload
```

Start the frontend in a second Terminal window:

```bash
cd "$HOME/Projects/fast-search"
npm run dev
```

Open http://127.0.0.1:5173. Local imports and reports are stored under `data/` and `reports/` and are git-ignored.

Browser uploads use temporary private sessions. The server stores only parsed messages and index artifacts in an isolated directory under the server account's OS temporary folder. An HttpOnly, SameSite=Strict cookie selects the session. HTTPS responses set Secure cookies. Google assist is blocked for upload sessions in both the API and UI.

End session waits for in-flight requests, closes SQLite and vector maps, and deletes the upload directory. The public collection and its saved benchmarks remain available. A replacement upload becomes active only after its index is complete. Failed replacements preserve the last completed upload. Deletion failures are reported as pending and retried periodically.

The default inactivity timeout is 30 minutes. Set `RECALLTREE_SESSION_TIMEOUT_SECONDS` and `RECALLTREE_CLEANUP_INTERVAL_SECONDS` in the backend environment to change the timeout and cleanup interval. Status checks do not extend inactivity. Searches, conversation reads, and successful uploads count as activity. Cleanup runs on startup and periodically while the API is running. If the server is stopped, expired files are removed on the next startup. Tab-close events are not required.

Temporary content is accessible to the server's OS account and is protected by that account's temporary-folder permissions. Session access logs and private exception details are suppressed, and uploads cannot be benchmarked. Content-free lock and revocation markers remain outside upload directories to coordinate workers and prevent stale private requests from reaching Google. Previously imported records already in the main dataset are outside this cleanup and remain untouched.

To capture an intermittent server failure, run the API with its console output saved locally:

```powershell
New-Item -ItemType Directory -Force .\data | Out-Null
python -m uvicorn backend.main:app --reload 2>&1 | Tee-Object -FilePath .\data\uvicorn.log
```

On macOS, with the virtual environment activated:

```bash
mkdir -p ./data
python -m uvicorn backend.main:app --reload 2>&1 | tee ./data/uvicorn.log
```

The frontend reads `/api/status` through Vite's proxy to `127.0.0.1:8000`. Check the collection displayed above the examples. An HTTP 500 traceback appears in the Uvicorn console or `data/uvicorn.log` when using the command above. A proxy connection failure appears in the Vite terminal. A successful search with zero matches is an empty result.

## Import and benchmark

```powershell
python -m backend.ingest --dataset chatgpt --path .\conversations.json --index-dir .\data\local
python -m backend.ingest --dataset oasst1 --split train --language en --max-messages 10000 --index-dir .\data\oasst1
python -m backend.ingest --dataset wildchat --split train --max-messages 100000 --index-dir .\data\wildchat
python -m backend.benchmark --index-dir .\data\oasst1 --output-dir .\reports
```

On macOS, run these commands from the project folder with the virtual environment activated. The ChatGPT example reads an export from your Downloads folder:

```bash
python -m backend.ingest --dataset chatgpt --path "$HOME/Downloads/conversations.json" --index-dir ./data/local
python -m backend.ingest --dataset oasst1 --split train --language en --max-messages 10000 --index-dir ./data/oasst1
python -m backend.ingest --dataset wildchat --split train --max-messages 100000 --index-dir ./data/wildchat
python -m backend.benchmark --index-dir ./data/oasst1 --output-dir ./reports
```

To open a specific imported index in the app, select it before starting the API:

```powershell
$env:RECALLTREE_DATA_DIR = (Resolve-Path .\data\oasst1).Path
uvicorn backend.main:app --reload
```

On macOS, select the index using a forward-slash path:

```bash
export RECALLTREE_DATA_DIR="$PWD/data/oasst1"
python -m uvicorn backend.main:app --reload
```

Public dataset loaders use Hugging Face `datasets` streaming where possible. Set `--revision`, `--batch-size`, `--seed`, and `--language` for reproducible ingestion. Full downloads can take substantial disk space. OpenAssistant source: [OpenAssistant/oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1). WildChat source: [allenai/WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M). ChatGPT imports use the user's local export.

## Optional Google query suggestion

Copy `.env.example` to `.env`, set `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`), then restart the API. The toggle is off by default. Only the entered query and allowed-mode names are sent; conversation text and vectors remain local. Requests time out and fall back to local retrieval.

## Search behavior

Keyword tokenization uses Unicode alphanumeric runs, lowercases text, and keeps terms of length at least two. Exact Keywords does exact normalized term matching and intersects sorted message ID lists. Ranked Keywords uses SQLite FTS5 BM25. Semantic Tree traverses persisted median-projection splits over a memory-mapped vector file; Exact Semantic uses a blockwise scan over the same vectors. Hybrid uses reciprocal rank fusion. The synthetic demo uses a deterministic local hashing encoder. Set `RECALLTREE_EMBEDDING_MODEL` to a locally installed Sentence Transformers model before ingestion to use it; a missing or incompatible configured model is reported and does not silently switch encoders.

## Status

Benchmark results are produced by `backend.benchmark` and saved as JSON/CSV. The UI separates real data imports from synthetic runs and reads only saved reports. Index generations are immutable; a completed generation becomes active only after vectors, IDs, tree, and manifest are written.
