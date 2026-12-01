# ClipSeek

Search long videos by what is **said** and what is **shown**. Ask "where does the instructor draw the LSTM cell?" and get the exact timestamp, the matching frame, and a grounded answer with citations.

Built almost entirely from pretrained models (Whisper, SigLIP, a text embedder, a cross-encoder reranker, an LLM). The engineering and the evaluation are the point.

## Architecture

```
video ──► Whisper ──► transcript ──► time-window chunks ─┬─► BM25 index ─────────┐
   │                                                     └─► dense text index ───┤
   └──► scene-change keyframes ─┬─► SigLIP image index ──────────────────────────┤
                                └─► VLM caption (+ on-screen text) ► caption idx ┤
                                                                                 ▼
 query ─────────────────────────────────────────► reciprocal rank fusion ► cross-encoder rerank
                                                                                 ▼
                                                  top moments ► grounded answer with [video @ mm:ss] citations
```

Four retrieval signals (`bm25`, `dense`, `caption`, `visual`) each return ranked moments. They are fused with RRF, optionally reranked, and every run is scored by the eval harness so each component has to earn its place.

### Key design decisions

- **Time-window chunking** (30s window, 15s stride): creates overlapping segments so a topic that spans a window boundary still gets found. Each chunk's real span is the extent of the speech inside it, not the nominal window.
- **Visual-only chunks**: frames far from any speech get their own searchable moment, so a silent diagram can still be retrieved.
- **Four signals → RRF**: each signal independently ranks candidates, then reciprocal rank fusion (k=60) combines them without needing comparable scores. Deduplication within each ranking prevents one signal from flooding.
- **Grounded answers**: the LLM answers only from retrieved evidence, cites `[video @ mm:ss]`, and says "INSUFFICIENT EVIDENCE" when the retrieval misses.
- **Ablation-driven evaluation**: 8 configs are compared (bm25, dense, text-hybrid, visual-only, caption-only, fused, fused+rerank, text+rerank), broken down by spoken/visual/mixed question types.

## Requirements

- Python 3.10+ and `ffmpeg` (`sudo apt install ffmpeg` on Ubuntu/WSL, `brew install ffmpeg` on Mac)
- ~6 GB free disk for model downloads (Whisper, SigLIP, bge, reranker; one-time)
- RAM: 8 GB is enough with the `base` Whisper model and CPU. A GPU is optional but speeds up ingest a lot
- For free local answers: [Ollama](https://ollama.com) with a pulled model (e.g. `llama3.1`)

## Quickstart (zero cost, everything local)

```bash
# 1. Clone and enter the repo
#    (WSL users: clone inside your Linux home, e.g. ~/projects, NOT /mnt/c. It is much faster.)
git clone https://github.com/Aarjo-hash/clipseek.git
cd clipseek

# 2. Create a virtualenv and install
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -e ".[dev,asr,vision,text,app]" yt-dlp

# 3. Local LLM for answers (skip if you use the Anthropic backend)
ollama pull llama3.1

# 4. Run the tests (no models needed)
make test

# 5. Get a video: paste a link, no file uploads needed
clipseek download "https://www.youtube.com/watch?v=aircAruvnKk" --name neural_nets

# 6. Process and index it with the free config
clipseek --config configs/free.yaml ingest data/videos
clipseek --config configs/free.yaml index

# 7. Search from the terminal
clipseek --config configs/free.yaml search "how does backprop work" --mode fused --rerank

# 8. Or use the web UI / API
export CLIPSEEK_CONFIG=configs/free.yaml
make ui      # Streamlit demo at http://localhost:8501
make api     # FastAPI at http://localhost:8000 (OpenAPI docs at /docs)
```

The first `ingest` downloads models (a few minutes). Later runs reuse them.

### Using your own videos

Copy any `.mp4`/`.mkv` files into `data/videos/` and run steps 6-8. Other ways to get videos:

```bash
clipseek download URL1 URL2 URL3        # several links at once
clipseek download URL --ingest          # download and ingest in one step
python scripts/download_samples.py      # 5 curated sample videos
```

### Using the Anthropic API instead (optional, paid)

```bash
pip install -e ".[llm]"
export ANTHROPIC_API_KEY=...
# then set answer.backend: anthropic (and optionally caption.backend: anthropic) in configs/default.yaml
```

### Troubleshooting

| Problem | Fix |
|---|---|
| `pip install -e` fails with `build_editable` error | `pip install --upgrade pip setuptools wheel`, then retry |
| `Cannot reach Ollama at http://localhost:11434` | Start Ollama (`ollama serve`) and check `curl http://localhost:11434` |
| WSL cannot see Windows-installed Ollama | Install Ollama inside WSL, or set `answer.ollama_url` to the Windows host address |
| Ingest is very slow | Use a smaller Whisper model in the config, or a GPU, or shorter videos |
| `ffmpeg not found` | Install ffmpeg (see Requirements) |
| Out of memory | Use `asr.model_size: base`, keep `caption.backend: none`, process one video at a time |

### Backend options (zero cost vs paid)

| Component | Free backend | Paid backend |
|---|---|---|
| Speech → text | faster-whisper (always free) | — |
| Frame search | SigLIP (always free) | — |
| Text search | bge-small + BM25 (always free) | — |
| Reranker | bge-reranker-base (always free) | — |
| **Captioning** | `florence2` (0.8 GB) or `blip2` (3.5 GB) | `anthropic` (Claude Haiku) |
| **Q&A answers** | `ollama` (any local LLM) or `transformers` (TinyLlama) | `anthropic` (Claude Sonnet) |

Set backends in `configs/default.yaml` or use the ready-made `configs/free.yaml`:

```yaml
caption:
  backend: florence2       # none | florence2 | blip2 | anthropic
answer:
  backend: ollama          # ollama | transformers | anthropic
  model: llama3.1          # any model you've pulled in Ollama
```

### Docker

```bash
# After running ingest + index locally:
docker-compose up                       # API + UI
```

## Evaluation

1. Write `eval_data/questions.jsonl` (guide in `eval_data/README.md`).
2. `clipseek eval` runs every ablation in `configs/default.yaml` and prints Recall@k and MRR, overall and for spoken / visual / mixed questions. Results land in `experiments/` (one JSON per run plus an appended `results.csv`).
3. `clipseek compare` shows ablation deltas and best config per question type.

A retrieved span counts as correct if it overlaps the ground-truth span widened by `eval.tolerance_s` (default 10 s).

## CLI Commands

| Command | Description |
|---|---|
| `clipseek download <urls>` | Download videos from YouTube/Vimeo/etc. via yt-dlp |
| `clipseek ingest <paths>` | Transcribe, extract keyframes, optionally caption |
| `clipseek index` | Build search indexes from processed videos |
| `clipseek search <query>` | Search from the terminal |
| `clipseek eval` | Run all ablation configs and report metrics |
| `clipseek compare` | Compare experiment runs with ablation delta analysis |
| `clipseek stats` | Show corpus and index statistics |
| `clipseek transcript <id>` | Print a transcript with timestamps |

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check with index stats |
| GET | `/stats` | Detailed corpus statistics |
| GET | `/search?q=...` | Search with mode, top_k, rerank params |
| POST | `/answer` | Grounded Q&A from retrieved evidence |
| GET | `/frame?path=...` | Serve a keyframe image |
| GET | `/videos` | List indexed videos |

## Build roadmap

- [x] Phase 0: repo, config, tests, CLI
- [ ] Phase 1: write 100+ eval questions, freeze a test split
- [ ] Phase 2: ingest your videos, record text-only baselines (bm25, dense)
- [ ] Phase 3: add captions + SigLIP, run the fused ablations
- [ ] Phase 4: reranker and grounded answers, measure abstention behavior
- [ ] Phase 5: UI polish, cost and latency numbers, demo video, results section below

## Results (fill in)

| config | R@1 | R@5 | MRR | notes |
|---|---|---|---|---|
| bm25 | | | | |
| dense | | | | |
| fused | | | | |
| fused + rerank | | | | |

Cost to index one hour of video: **TODO**. p95 query latency: **TODO**.

## Known limitations (fill in as you find them)

- TODO: what kinds of questions still fail, and why.

## Layout

```
clipseek/ingest    transcribe, keyframes, captions, chunking, per-video pipeline
clipseek/index     embedders, BM25, vector store, index build/load
clipseek/retrieve  RRF fusion, reranker, Retriever (any mix of signals)
clipseek/answer    grounded answer with citations and abstention
clipseek/eval      timestamp-aware metrics, ablation runner, experiment comparison
clipseek/app       FastAPI service and Streamlit UI
clipseek/perf      lightweight performance tracking
scripts/           sample video download, utilities
experiments/       result JSON/CSV from every eval run
docs/              experiment log
```
