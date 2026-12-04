# Local LLM Evaluator

A local-first benchmarking and evaluation platform for comparing open-source large language models across inference runtimes, configurations, workloads, and hardware environments.

The goal is to help answer:

> Given the hardware, requirements, and constraints of a particular application, which open-source model should I use, and why?

Rather than producing a generic model leaderboard, this project evaluates the tradeoffs between model quality, inference performance, resource consumption, and reliability across different workloads.

The platform uses local inference through Ollama and open-source models, avoiding dependence on paid model APIs.

## Project Goals

The evaluator focuses on four primary dimensions:

- **Quality:** Task-specific correctness and output quality.
- **Performance:** Time to first token (TTFT), total latency, and generation throughput.
- **Resource Usage:** GPU memory, system RAM, and GPU utilization.
- **Reliability:** Success rates, errors, timeouts, and consistency across repeated executions.

These dimensions are evaluated independently rather than blindly combined into a single score. The goal is to provide application-specific recommendations that explain the tradeoffs behind model selection.

## Documentation

The documentation is organized into focused guides:

| Guide | Description |
|---|---|
| [Getting Started](docs/getting-started.md) | Installation, prerequisites, and running your first experiments. |
| [Architecture](docs/architecture.md) | System architecture, execution workflows, and component responsibilities. |
| [Configuration](docs/configuration.md) | YAML configuration formats, fields, validation, and examples. |
| [Development](docs/development.md) | Running tests, working with the codebase, and operating the execution worker. |

## Architecture Overview

The project separates three important dimensions:

- **Models:** Qwen, DeepSeek, Gemma, StarCoder, and other open-source models.
- **Inference Runtimes:** Ollama initially, with an architecture designed to support additional inference engines.
- **Configurations:** Temperature, maximum tokens, quantization, context length, GPU offloading, and other inference settings.

This separation makes it possible to compare models across workloads without coupling evaluation logic to a particular inference engine.

### Benchmarking

A YAML-driven experiment framework defines and executes benchmark workloads.

The benchmark pipeline:

1. Loads experiment and model configurations.
2. Executes warmup and measured inference requests.
3. Captures client-observed latency and runtime-provided metrics.
4. Monitors GPU and system resource usage.
5. Records failures without terminating the entire experiment suite.
6. Calculates statistical summaries and reliability metrics.
7. Collects hardware and software environment metadata.
8. Persists structured JSON results.

Experiments currently execute sequentially to reduce interference between workloads and improve the consistency of hardware measurements.

### Model Quality Evaluation

Quality evaluation is separate from performance benchmarking and supports three strategies:

| Strategy | Purpose |
|---|---|
| Deterministic | Compare generated outputs against predefined expected results and executable test cases. |
| LLM-as-a-Judge | Evaluate responses against weighted qualitative rubrics. |
| Hybrid | Combine deterministic execution results with rubric-based evaluation. |

Generated code is submitted to an execution backend rather than executed directly inside the evaluator process. The project supports local Docker execution and a remote Docker worker, allowing inference and evaluation orchestration to run separately from code execution.

Hybrid evaluation uses deterministic evidence to constrain scores when a task has executable requirements. This helps prevent a high qualitative score from masking code that fails its tests.

### Retrieval-Augmented Generation (RAG)

The project includes a configurable RAG evaluation pipeline implemented in Python.

The pipeline supports:

- Document ingestion from TXT, Markdown, PDF, DOCX, CSV, and XLSX files.
- Configurable fixed-size text chunking with overlap.
- Local embeddings through Ollama, including `nomic-embed-text`.
- Persistent vector storage through Qdrant.
- Configurable retrieval depth and local generation models.
- Retrieval evaluation using Recall@K, Precision@K, Mean Reciprocal Rank, and NDCG@K.
- Lexical answer evaluation using token precision, recall, and F1.
- Structured result persistence for experiment analysis.

Semantic faithfulness, answer relevance, and context relevance evaluation are planned extensions; they are not currently implemented.

## Technology Stack

| Area | Technologies |
|---|---|
| Language | Python 3.12 |
| Inference | Ollama |
| Configuration | YAML |
| Benchmarking | Custom experiment framework |
| Resource Monitoring | psutil, NVIDIA Management Library |
| Code Execution | Docker, FastAPI, Uvicorn |
| RAG Embeddings | Ollama embedding models |
| Vector Database | Qdrant |
| Document Processing | PyMuPDF, python-docx, openpyxl |
| Testing | pytest |
| Result Storage | JSON and JSONL |

## Repository Structure

```text
local-llm-evaluator/
├── benchmark/       # Benchmark execution and experiment implementations
├── data/            # Evaluation datasets and supporting data
├── evaluation/      # Deterministic, judge, and hybrid evaluation
├── examples/        # YAML configurations and example workloads
├── execution/       # Local and remote code execution backends
├── experiments/     # Experiment orchestration and shared infrastructure
├── monitoring/      # Hardware and resource monitoring
├── rag/             # RAG ingestion, retrieval, generation, and evaluation
├── results/         # Published and local experiment results
├── runtimes/        # Model inference runtime implementations
├── scripts/         # Benchmark and evaluation entry points
├── tests/           # Automated test suite
├── worker/          # Remote Docker execution worker
├── docs/            # Project documentation
└── requirements.txt
```

## Getting Started

### Prerequisites

- Python 3.12
- [Ollama](https://ollama.com/)
- At least one locally available model
- Docker, for workflows that execute generated code

Some workflows, such as RAG evaluation, do not require the remote execution worker.

### Installation

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/StephenLee129/Local-LLM-Evaluator.git
cd Local-LLM-Evaluator

python -m venv .venv
```

Activate the environment:

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

**Windows (Git Bash):**

```bash
source .venv/Scripts/activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For the complete setup, Ollama model configuration, and worker instructions, see the [Getting Started Guide](docs/getting-started.md).

## Running Experiments

### Benchmark Suite

Run a basic code-generation benchmark:

```bash
python -m scripts.benchmark.run_suite examples/benchmark/basic-code-generation.yaml
```

Run a stress-test benchmark:

```bash
python -m scripts.benchmark.run_suite examples/benchmark/stress-test.yaml
```

### Coding Evaluation

Run the Python Basics evaluation:

```bash
python -m scripts.evaluation.run_evaluation
```

Run a multi-model comparison:

```bash
python -m scripts.evaluation.run_model_comparison examples/comparison/python-coding-gauntlet.yaml
```

Run a hybrid evaluation:

```bash
python -m scripts.evaluation.run_hybrid_evaluation examples/hybrid-evaluation/python-coding-gauntlet.yaml
```

The coding evaluation workflows require a reachable execution worker. See the [Getting Started Guide](docs/getting-started.md) for worker setup.

### RAG Evaluation

Run the basic RAG experiment:

```bash
python -m scripts.rag.evaluate_basic_rag
```

Optionally specify a configuration:

```bash
python -m scripts.rag.evaluate_basic_rag --config examples/rag/basic-rag.yaml
```

RAG evaluation uses local embedding, retrieval, and generation components and does not require the code execution worker.

### Tests

Run the automated test suite:

```bash
pytest
```

See the [Development Guide](docs/development.md) for test organization, subsystem-specific commands, and development workflows.

## Benchmark Results

The following results are representative experiments conducted on a local machine with an NVIDIA RTX 3080 (10 GB VRAM), approximately 32 GB of system RAM, and Ollama.

Results are workload- and environment-specific. They should not be interpreted as universal model performance rankings.

### Inference Benchmark

**Model:** Qwen2.5-Coder 7B

| Metric | Result |
|---|---:|
| Measured iterations | 5 |
| Warmup iterations | 2 |
| Mean client latency | 426.3 ms |
| Time to first token | 37.5 ms |
| Generation duration | 387.3 ms |
| Generation throughput | 126.55 tokens/sec |
| Successful requests | 100% |

### Stress Test

**Model:** Qwen2.5-Coder 7B

| Metric | Result |
|---|---:|
| Measured iterations | 100 |
| Total duration | 247.76 s |
| Mean client latency | 2.394 s |
| Time to first token | 29.36 ms |
| Generation throughput | 127.18 tokens/sec |
| Successful requests | 100% |
| GPU memory after warmup | Approximately 6.86 GB |
| GPU utilization after warmup | Approximately 97% |

The run did not show obvious progressive memory accumulation or sustained performance degradation. Resource measurements reflect system-wide observations rather than isolated model-attributed usage. This experiment does not establish concurrent-load performance or runtime recovery behavior.

### Python Basics Evaluation

An initial deterministic evaluation using a small Python task dataset produced:

| Metric | Result |
|---|---:|
| Tasks | 10 |
| Test cases | 60 |
| Tasks passed | 100% |
| Test cases passed | 100% |
| Generation time | 4.87 s |
| Remote execution time | 13.61 s |
| Total duration | 20.62 s |

This is a small initial evaluation dataset, not a general measure of coding ability.

### Multi-Model Coding Comparison

A nine-model comparison used the `python-coding-gauntlet` dataset (version 1.2.0), containing five tasks, thirteen deterministic test cases, and a combination of hybrid and judge-based evaluation.

| Model | Tasks Passed | Tests Passed | Judge Score |
|---|---:|---:|---:|
| Qwen2.5-Coder 1.5B | 3/5 | 4/13 | 3.27 |
| Qwen2.5-Coder 3B | 3/5 | 8/13 | 3.39 |
| Qwen2.5-Coder 7B | 4/5 | 13/13 | 3.91 |
| DeepSeek-Coder 1.3B | 2/5 | 5/13 | 3.29 |
| DeepSeek-Coder 6.7B | 3/5 | 4/13 | 3.21 |
| StarCoder2 3B | 2/5 | 5/13 | 2.81 |
| StarCoder2 7B | 1/5 | 0/13 | 2.65 |
| CodeGemma 2B | 1/5 | 0/13 | 2.90 |
| Yi-Coder 1.5B | 4/5 | 9/13 | 3.84 |

Judge scores are averages over successfully judged tasks; judge errors can reduce the number of evaluated samples. The comparison uses a small Python-only dataset, one machine, and one inference setup. It is an example of the evaluation workflow rather than a definitive model ranking.

## Design Principles

- **Local-first:** Prefer local inference and open-source tooling.
- **Runtime independence:** Keep evaluation logic separate from model-serving implementations.
- **Reproducibility:** Use versioned datasets, explicit configurations, and structured results.
- **Traceability:** Preserve generated outputs, execution details, test outcomes, and evaluation scores.
- **Isolation:** Execute generated code through constrained execution backends.
- **Incremental extensibility:** Add runtimes, workloads, and evaluation strategies without replacing existing components.

## Roadmap

Potential areas of future development include:

- Additional inference runtime integrations.
- More benchmark workloads and versioned evaluation datasets.
- Semantic RAG answer evaluation, including faithfulness and relevance.
- Expanded RAG retrieval and generation comparisons.
- More comprehensive resource attribution and concurrency testing.
- Improved experiment reporting and cross-run comparisons.
