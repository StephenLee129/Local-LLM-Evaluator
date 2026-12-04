# Development Guide

This guide covers the development workflow for Local LLM Evaluator, including running tests, working with the codebase, and operating the remote code execution worker.

## Development Environment

The project uses:

- Python 3.12+
- `pytest` for automated tests
- Ollama for local model inference
- Docker for isolated Python code execution
- FastAPI and Uvicorn for the execution worker
- Qdrant for vector storage in RAG experiments

Install the project dependencies from the repository root:

```bash
pip install -r requirements.txt
```

Activate the virtual environment before running project commands.

**Windows (Git Bash):**

```bash
source .venv/Scripts/activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

See [Getting Started](getting-started.md) for the complete environment setup.

## Running Tests

The project uses `pytest`. Tests are organized by the package or subsystem they cover:

```text
tests/
├── benchmark/
├── evaluation/
├── execution/
├── experiments/
├── monitoring/
├── rag/
└── runtimes/
```

### Run the complete test suite

From the repository root:

```bash
python -m pytest -v
```

For a more concise summary:

```bash
python -m pytest
```

### Run tests for a specific subsystem

Run an individual test directory:

```bash
python -m pytest tests/benchmark/ -v
python -m pytest tests/evaluation/ -v
python -m pytest tests/execution/ -v
python -m pytest tests/experiments/ -v
python -m pytest tests/monitoring/ -v
python -m pytest tests/rag/ -v
python -m pytest tests/runtimes/ -v
```

Run an individual test module:

```bash
python -m pytest tests/rag/test_rag_retrieval.py -v
```

Run a specific test by name:

```bash
python -m pytest tests/rag/test_rag_retrieval.py -k retrieval
```

### Test conventions

Tests use standard pytest features, including:

- **Fixtures** to provide reusable test data and dependencies.
- **Parametrized tests** to exercise multiple inputs and edge cases.
- **Monkeypatching** to replace dependencies and isolate behavior.
- **Subsystem-specific test modules** to keep tests close to the functionality they cover.

When adding functionality, add tests in the corresponding `tests/` package. Prefer focused tests that cover expected behavior, invalid inputs, and failure conditions.

The repository does not currently define a separate pytest configuration file, lint configuration, formatting configuration, or automated GitHub Actions workflow.

## Remote Code Execution Worker

Coding evaluations use a remote execution backend to run generated Python code in isolated Docker containers.

The architecture separates model inference from code execution:

```text
Local Evaluator
      |
      | HTTP request
      | X-Worker-Token
      v
FastAPI Execution Worker
      |
      v
Docker Execution Backend
      |
      v
Ephemeral Python Container
      |
      v
Execution Result
```

The evaluator submits code and optional standard input to the worker. The worker executes the code and returns standard output, standard error, exit code, execution duration, and timeout status.

### Worker requirements

Before starting the worker, ensure:

1. Docker is installed and its daemon is running.
2. The `python:3.12-slim` image is available locally.
3. The Python project dependencies are installed.
4. A shared worker authentication token is configured.

The Docker backend uses `--pull=never`, so it will not automatically download the execution image.

Pull the image once:

```bash
docker pull python:3.12-slim
```

Verify Docker is available:

```bash
docker info
```

### Configure worker authentication

The worker uses the `LLM_EVAL_WORKER_TOKEN` environment variable as a shared secret.

Generate a token with Python:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Set the token in the terminal where the worker will run:

**Windows (Git Bash):**

```bash
export LLM_EVAL_WORKER_TOKEN="your-generated-token"
```

**PowerShell:**

```powershell
$env:LLM_EVAL_WORKER_TOKEN = "your-generated-token"
```

The evaluator process must use the same token.

### Start the worker

From the repository root, with the virtual environment activated and the token configured:

```bash
uvicorn worker.app:app --host 127.0.0.1 --port 8765
```

The default remote execution backend URL is:

```text
http://127.0.0.1:8765
```

For a worker running on another machine, bind Uvicorn to an appropriate network interface and configure the evaluator's worker URL:

```bash
export LLM_EVAL_WORKER_URL="http://worker-host:8765"
```

The worker and evaluator must have matching authentication tokens.

### Worker endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/health` | Reports worker health and backend name |
| POST | `/api/v1/execute` | Executes submitted Python code |

The health endpoint does not require authentication. Execution requests must include the `X-Worker-Token` header.

You can check worker availability with:

```bash
curl http://127.0.0.1:8765/api/v1/health
```

A healthy response identifies the execution backend.

### Execution limits and isolation

The Docker backend applies resource and security restrictions to submitted code:

| Setting | Limit |
|---|---|
| Execution timeout | 30 seconds |
| Container memory | 128 MB |
| CPU allocation | 0.5 CPU |
| Process limit | 32 |
| Temporary storage | 16 MB per temporary filesystem |
| Code size | 16,000 bytes |
| Captured output | 100,000 characters |

Containers run with:

- Network access disabled
- A read-only root filesystem
- A non-root user
- Linux capabilities dropped
- `no-new-privileges` enabled
- Temporary writable filesystems for `/tmp` and `/workspace`

The worker also enforces:

- A maximum request body size of 256 KB
- A maximum of two concurrent executions
- Authentication for execution requests

Requests that exceed the concurrency limit receive HTTP 429. Missing or invalid authentication receives HTTP 401. An unconfigured worker token results in HTTP 503.

These restrictions reduce execution risk but should not be treated as a guarantee that arbitrary untrusted code is safe. Do not expose the worker directly to the public internet. For remote deployments, use an appropriately secured private network or a protected transport layer such as a VPN or TLS-enabled reverse proxy.

### Worker environment variables

| Variable | Purpose | Default |
|---|---|---|
| `LLM_EVAL_WORKER_TOKEN` | Shared authentication token | Not configured |
| `LLM_EVAL_WORKER_URL` | Base URL used by the remote execution backend | `http://127.0.0.1:8765` |

The remote backend also supports explicit URL and token arguments when instantiated programmatically.

## Running Development Experiments

The project exposes runnable scripts under `scripts/`.

### Benchmark experiments

Run a benchmark suite:

```bash
python -m scripts.benchmark.run_suite examples/benchmark/basic-code-generation.yaml
```

Run the stress-test configuration:

```bash
python -m scripts.benchmark.run_suite examples/benchmark/stress-test.yaml
```

Benchmark experiments use the configured inference runtime and collect performance and resource measurements.

### Coding evaluations

Run the basic Python evaluation:

```bash
python -m scripts.evaluation.run_evaluation
```

This script uses the configured local evaluation dataset and requires a reachable execution worker.

Run a multi-model comparison:

```bash
python -m scripts.evaluation.run_model_comparison examples/comparison/python-coding-gauntlet.yaml
```

The comparison runner evaluates the configured models against a shared dataset. Coding evaluations that execute generated code require the remote worker to be running.

### Hybrid evaluations

Run a hybrid evaluation:

```bash
python -m scripts.evaluation.run_hybrid_evaluation examples/hybrid-evaluation/python-coding-gauntlet.yaml
```

Hybrid evaluation combines deterministic test execution with LLM-as-judge scoring. It requires Ollama and a reachable remote execution worker.

### RAG experiments

Run the basic RAG experiment:

```bash
python -m scripts.rag.evaluate_basic_rag
```

Or provide a configuration explicitly:

```bash
python -m scripts.rag.evaluate_basic_rag --config examples/rag/basic-rag.yaml
```

RAG experiments use local document ingestion, embeddings, vector storage, retrieval, generation, and evaluation. They do not require the remote code execution worker.

See [Configuration](configuration.md) for supported YAML fields and configuration examples.

## Working With Results and Generated Files

The repository distinguishes between local experiment output and published results:

```text
results/
├── local/
└── published/
```

- `results/local/` contains locally generated experiment results and is ignored by Git.
- `results/published/` contains intentionally tracked benchmark results.

Local RAG vector-store data is also excluded from version control.

Avoid committing temporary experiment output, local vector-store files, virtual environments, Python bytecode, or environment files.

The `.gitignore` file excludes:

- Python cache files and pytest cache
- Virtual environments
- `.env` files
- IDE and operating-system files
- Local benchmark results
- Local vector-store data

## Development Guidelines

When extending the project:

1. Keep inference runtimes, execution backends, experiment orchestration, and evaluation logic separated.
2. Prefer configuration-driven behavior over hardcoded experiment settings.
3. Keep experiments reproducible by recording their configuration and results.
4. Add tests alongside new functionality.
5. Handle external runtime, worker, and infrastructure failures explicitly.
6. Preserve the local-first design and avoid introducing unnecessary paid API dependencies.

For an overview of the architecture and subsystem responsibilities, see [Architecture](architecture.md).