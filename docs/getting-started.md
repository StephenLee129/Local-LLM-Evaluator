# Getting Started

This guide covers installing Local LLM Evaluator, configuring its local inference runtime, and running the benchmark, coding evaluation, and RAG examples.

## Prerequisites

### Required

- Python 3.12 or later
- [Ollama](https://ollama.com/) installed and running
- Git

### Optional, depending on the workflow

- Docker Engine: required for the remote code execution worker used by coding evaluation and model comparison.
- NVIDIA GPU: recommended for GPU resource monitoring and accelerated inference.
- NVIDIA drivers: required for NVIDIA GPU monitoring.

The benchmark and RAG workflows do not require the remote Docker worker.

## Installation

Clone the repository and enter its directory:

```bash
git clone https://github.com/StephenLee129/Local-LLM-Evaluator.git
cd Local-LLM-Evaluator
```

Create and activate a virtual environment.

**Windows — Git Bash:**

```bash
python -m venv .venv
source .venv/Scripts/activate
```

**Windows — PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

Install Python dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Configure Ollama

Start Ollama and pull the models required by the workflows you intend to run.

For the benchmark and coding evaluation examples:

```bash
ollama pull qwen2.5-coder:7b
```

For the model comparison example, pull the generation models listed in `examples/comparison/python-coding-gauntlet.yaml` and the judge model:

```bash
ollama pull qwen2.5-coder:1.5b
ollama pull qwen2.5-coder:3b
ollama pull qwen2.5-coder:7b

ollama pull deepseek-coder:1.3b
ollama pull deepseek-coder:6.7b

ollama pull starcoder2:3b
ollama pull starcoder2:7b

ollama pull codegemma:2b
ollama pull yi-coder:1.5b

ollama pull qwen2.5:3b
```

For the RAG example:

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

You only need to pull the models used by the workflow you plan to run.

Verify that Ollama is available:

```bash
ollama list
```

## Run a Benchmark

The benchmark runner executes an experiment suite defined in YAML.

Run the basic code-generation benchmark:

```bash
python -m scripts.benchmark.run_suite examples/benchmark/basic-code-generation.yaml
```

The example performs two warmup runs followed by five measured iterations.

Run the 100-iteration stress test:

```bash
python -m scripts.benchmark.run_suite examples/benchmark/stress-test.yaml
```

Specify a custom output directory if desired:

```bash
python -m scripts.benchmark.run_suite examples/benchmark/basic-code-generation.yaml --output-dir results/custom
```

Benchmark results are saved as structured JSON. By default, local results are written under `results/local/`.

## Run Coding Evaluation

Coding evaluation generates Python solutions and executes them against deterministic test cases.

The current single-dataset runner uses the `python-basics` dataset and `qwen2.5-coder:7b`:

```bash
python -m scripts.evaluation.run_evaluation
```

### Remote execution worker

The coding evaluation runner uses `RemoteExecutionBackend`. This backend sends generated code to a separate HTTP worker that executes it through Docker.

To use coding evaluation or model comparison, configure a worker.

On the worker machine:

1. Install Docker and ensure the Docker daemon is running.
2. Clone the repository and install its Python dependencies.
3. Configure a shared authentication token.
4. Start the worker service.

**PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

$env:LLM_EVAL_WORKER_TOKEN = "<shared-secret>"

python -m uvicorn worker.app:app --host 0.0.0.0 --port 8765
```

The worker exposes:

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/health` | Health check |
| `POST /api/v1/execute` | Execute submitted Python code |

The health endpoint can be checked without authentication:

```bash
curl http://localhost:8765/api/v1/health
```

On the machine running the evaluator, configure the worker URL and the same shared token.

**PowerShell:**

```powershell
$env:LLM_EVAL_WORKER_URL = "http://<worker-address>:8765"
$env:LLM_EVAL_WORKER_TOKEN = "<shared-secret>"
```

**Git Bash / Linux / macOS:**

```bash
export LLM_EVAL_WORKER_URL="http://<worker-address>:8765"
export LLM_EVAL_WORKER_TOKEN="<shared-secret>"
```

For a worker running on the same machine, use:

```text
http://127.0.0.1:8765
```

The worker requires the `X-Worker-Token` header for execution requests. It also enforces request-size limits and allows at most two concurrent executions.

Keep the shared token private. Do not commit it to the repository.

### Run a model comparison

Once the worker is running and the required Ollama models are available, execute:

```bash
python -m scripts.evaluation.run_model_comparison examples/comparison/python-coding-gauntlet.yaml
```

The comparison configuration defines the dataset and generation models. The current comparison runner uses `qwen2.5:3b` as its judge model.

Comparison results are saved as structured JSON under `results/local/`.

## Run RAG Evaluation

The RAG example performs an end-to-end experiment:

1. Load documents and queries.
2. Split documents into chunks.
3. Generate embeddings using Ollama.
4. Index chunks in a local Qdrant vector store.
5. Retrieve relevant chunks for each query.
6. Generate context-grounded answers.
7. Evaluate retrieval and answer quality.
8. Persist the experiment results.

Run the example:

```bash
python -m scripts.rag.evaluate_basic_rag
```

The default configuration is:

```text
examples/rag/basic-rag.yaml
```

Specify another configuration with `--config`:

```bash
python -m scripts.rag.evaluate_basic_rag --config examples/rag/basic-rag.yaml
```

The example uses:

- Generation model: `qwen2.5:7b`
- Embedding model: `nomic-embed-text`
- Vector store: Qdrant
- Chunking: fixed-size, 500 characters with 50 characters of overlap
- Retrieval: top 3 results

The local vector store is persisted under `data/vector_stores/basic-rag/`.

RAG results include retrieval metrics such as Recall@K, Precision@K, MRR, and NDCG@K, along with lexical answer metrics such as token precision, recall, and F1.

Lexical overlap metrics measure similarity to reference answers; they do not establish factual correctness or semantic faithfulness.

## Run Tests

Run the complete test suite:

```bash
python -m pytest -v
```

Run tests for an individual subsystem:

```bash
python -m pytest tests/benchmark/ -v
python -m pytest tests/evaluation/ -v
python -m pytest tests/execution/ -v
python -m pytest tests/experiments/ -v
python -m pytest tests/monitoring/ -v
python -m pytest tests/rag/ -v
python -m pytest tests/runtimes/ -v
```

Most tests use mocks or controlled fixtures and do not require running every external service. Tests that exercise real integrations may require their corresponding services or local resources.

## Results and Generated Data

Local experiment results are written under:

```text
results/local/
```

The repository ignores local experiment results and local RAG vector-store data by default.

Curated published results can be stored separately under:

```text
results/published/
```

This separation keeps machine-specific experiment output distinct from results intentionally maintained in version control.

## Next Steps

- Read [Architecture](architecture.md) for an overview of the system components and how they interact.
- Read [Configuration](configuration.md) to understand experiment YAML files, datasets, and supported options.
- Read [Development](development.md) for instructions on running tests, working with the codebase, and operating the execution worker.
