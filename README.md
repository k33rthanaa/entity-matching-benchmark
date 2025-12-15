## Entity Matching Benchmark (TF-IDF vs Bi-Encoder vs Cross-Encoder)

This project is a minimal but end-to-end benchmark for entity matching / semantic search, comparing:

- **TF-IDF character n-gram retrieval**
- **Bi-encoder + FAISS (dense retrieval with SentenceTransformers)**
- **Cross-encoder reranking (pairwise scoring)**

It ships with a tiny toy dataset so you can run the full pipeline immediately, then swap in your own data and configs.

### 1. Project structure

- **`run_benchmark.py`**: Main entrypoint that runs the full pipeline and prints metrics + timing + memory.
- **`configs/default.yaml`**: YAML configuration for data paths, models, and hyperparameters.
- **`data/`**: Toy catalog, queries, and labels in CSV format.
  - `catalog.csv`
  - `queries.csv`
  - `labels.csv`
- **`src/em_bench/`**: Package scaffold for future refactors (data loading, retrieval, reranking, metrics, utils).
- **`outputs/`**: Placeholder for logs, plots, and reports.

### 2. Setup (Apple Silicon / macOS)

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install dependencies (Apple Silicon-friendly, CPU + Metal):

```bash
pip install -U \
  pandas numpy scipy scikit-learn tqdm \
  sentence-transformers transformers \
  faiss-cpu \
  rapidfuzz python-Levenshtein \
  pyarrow fastparquet \
  pydantic typer rich \
  psutil matplotlib pyyaml torch torchvision torchaudio
```

Optionally, save them:

```bash
pip freeze > requirements.txt
```

### 3. Running the benchmark

From the project root, with the virtualenv activated:

```bash
python run_benchmark.py
```

The script will:

- Load the toy `data/*.csv`.
- Build a TF-IDF character n-gram index and retrieve candidates.
- Encode catalog and queries with a bi-encoder and search via FAISS.
- Rerank bi-encoder candidates with a cross-encoder.
- Print **MRR**, **P@1**, **Recall@K**, **timings**, and **memory delta**.

On first run, SentenceTransformers and CrossEncoder will download their models from Hugging Face.

### 4. Using your own dataset

Put your data under `data/` (or another folder) and update `configs/default.yaml`:

- **`data.queries_path`**: Path to query table (CSV).
- **`data.catalog_path`**: Path to catalog table (CSV).
- **`data.label_path`**: Path to gold labels (CSV with query and catalog IDs).
- **`data.query_id` / `data.catalog_id`**: Column names for IDs.
- **`data.query_text_fields` / `data.catalog_text_fields`**: List of text columns to concatenate for matching.

Example for names + address ablation:

```yaml
query_text_fields: [name, address]
catalog_text_fields: [name, address]
```

Create multiple configs for ablations:

```bash
cp configs/default.yaml configs/names_only.yaml
cp configs/default.yaml configs/names_plus_address.yaml
```

Then edit the text field lists and run:

```bash
python run_benchmark.py  # currently reads configs/default.yaml
```

(You can later extend the script to accept `--config` CLI args.)

### 5. Latency/throughput notes

For more stable latency measurements on Linux or macOS:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run_benchmark.py
```

This avoids over-threading in BLAS and makes timings more reproducible.

### 6. Next steps / extensions

- Refactor `run_benchmark.py` into modules under `src/em_bench/`:
  - `data/` for loading and pre-processing.
  - `blocking/` for TF-IDF / lexical blocking.
  - `retrieval/` for dense retrieval (bi-encoder + FAISS).
  - `rerank/` for cross-encoder and other rerankers.
  - `metrics/` for MRR, Recall@K, P@1, etc.
- Add logging and richer reporting into `outputs/`.
- Add CLI (e.g. with `typer`) to select config file, models, and evaluation options.


