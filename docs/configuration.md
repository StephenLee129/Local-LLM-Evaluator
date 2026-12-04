# Configuration Guide

Local LLM Evaluator uses YAML configuration files to define benchmark suites, model comparisons, hybrid evaluations, and RAG experiments.

Each configuration format serves a different workflow. This guide describes the supported structures, fields, defaults, validation rules, and example commands.

## Table of Contents

- [Experiment Suites](#experiment-suites)
- [Benchmark Experiments](#benchmark-experiments)
- [Model Comparisons](#model-comparisons)
- [Hybrid Evaluations](#hybrid-evaluations)
- [RAG Experiments](#rag-experiments)
- [Configuration Validation](#configuration-validation)

---

## Experiment Suites

Experiment suites let you run multiple experiment types across one or more models using a single YAML file.

The suite configuration contains three top-level fields:

| Field | Required | Description |
|---|---|---|
| `name` | Yes | Nonempty name identifying the experiment suite |
| `models` | Yes | Nonempty list of model names |
| `experiments` | Yes | Nonempty list of experiment definitions |

Each experiment definition contains:

| Field | Required | Description |
|---|---|---|
| `type` | Yes | Registered experiment type, currently `benchmark` or `rag` |
| `config` | No | Mapping containing settings specific to that experiment |

### Example

```yaml
name: basic-code-generation

models:
  - qwen2.5-coder:7b

experiments:
  - type: benchmark
    config:
      task_id: code-generation-basic
      prompt: |
        Write a Python function called `is_palindrome`
        that accepts a string and returns True if the
        string is a palindrome, ignoring capitalization
        and spaces.
        Include a short explanation of your implementation.
      warmup_runs: 2
      iterations: 5
      temperature: 0.0
      max_tokens: 300
```

### Running a suite

```bash
python -m scripts.benchmark.run_suite examples/benchmark/basic-code-generation.yaml
```

The suite orchestrator runs each configured experiment for each model. Experiments execute sequentially, and individual failures are recorded so that subsequent experiments can still be attempted.

The suite runner currently supports the `benchmark` and `rag` experiment types.

---

## Benchmark Experiments

Benchmark experiments measure inference performance for a specific prompt and model.

Benchmark configuration fields:

| Field | Required | Default | Description |
|---|---|---|---|
| `task_id` | Yes | — | Identifier for the benchmark task |
| `prompt` | Yes | — | Prompt sent to the model |
| `warmup_runs` | No | `2` | Number of unmeasured warmup generations |
| `iterations` | No | `5` | Number of measured generations |
| `temperature` | No | `0.0` | Generation temperature |
| `max_tokens` | No | `150` | Maximum generated tokens; `null` disables the limit |

### Example

```yaml
name: basic-code-generation

models:
  - qwen2.5-coder:7b

experiments:
  - type: benchmark
    config:
      task_id: code-generation-basic
      prompt: |
        Write a Python function called `is_palindrome`
        that accepts a string and returns True if the
        string is a palindrome.
      warmup_runs: 2
      iterations: 5
      temperature: 0.0
      max_tokens: 300
```

### Configuration constraints

- `task_id` and `prompt` must be nonempty strings.
- `warmup_runs` must be a nonnegative integer.
- `iterations` must be a positive integer.
- `temperature` must be a nonnegative number.
- `max_tokens` must be a positive integer or `null`.

Warmup generations are excluded from measured benchmark iterations. Measured iterations collect inference timing and resource information when monitoring is available.

### Stress testing

For repeated inference measurements, increase the iteration count:

```yaml
name: stress-test

models:
  - qwen2.5-coder:7b

experiments:
  - type: benchmark
    config:
      task_id: stress-test
      prompt: |
        Write a Python function that calculates
        the factorial of a nonnegative integer.
      warmup_runs: 2
      iterations: 100
      temperature: 0.0
      max_tokens: 300
```

Run it with:

```bash
python -m scripts.benchmark.run_suite examples/benchmark/stress-test.yaml
```

---

## Model Comparisons

Model comparison configurations run multiple models against the same evaluation dataset.

Unlike experiment suites, comparison configurations use a standalone format.

### Configuration fields

| Field | Required | Default | Description |
|---|---|---|---|
| `dataset` | Yes | — | Dataset directory name under `evaluation/datasets/` |
| `models` | Yes | — | Nonempty list of models to compare |
| `temperature` | No | `0.0` | Generation temperature |
| `max_tokens` | No | `300` | Maximum generated tokens; `null` disables the limit |

### Example

```yaml
dataset: python-coding-gauntlet

models:
  - qwen2.5-coder:1.5b
  - qwen2.5-coder:3b
  - qwen2.5-coder:7b
  - deepseek-coder:1.3b
  - deepseek-coder:6.7b
  - starcoder2:3b
  - starcoder2:7b
  - codegemma:2b
  - yi-coder:1.5b

temperature: 0.0
max_tokens: 1000
```

### Dataset location

The `dataset` value identifies a directory under:

```text
evaluation/datasets/
```

For example:

```text
evaluation/datasets/
├── python-basics/
├── python-intermediate/
└── python-coding-gauntlet/
```

Each dataset contains metadata and task definitions.

### Configuration constraints

- `dataset` must be a nonempty string.
- `models` must be a nonempty list of unique, nonempty strings.
- `temperature` must be a finite, nonnegative number.
- `max_tokens` must be a positive integer or `null`.

### Running a comparison

```bash
python -m scripts.evaluation.run_model_comparison examples/comparison/python-coding-gauntlet.yaml
```

The comparison runner uses Ollama for generation and judging, with the judge model configured internally by the runner. Code execution uses the remote execution worker.

---

## Hybrid Evaluations

Hybrid evaluation combines deterministic code execution with LLM-as-a-judge assessment.

A hybrid configuration independently defines the generation model and judge model.

### Configuration fields

Top-level fields:

| Field | Required | Default | Description |
|---|---|---|---|
| `dataset` | Yes | — | Dataset directory name under `evaluation/datasets/` |
| `tasks` | Yes | — | `"all"` or a nonempty list of task IDs |
| `generation` | Yes | — | Generation model inference settings |
| `judge` | Yes | — | Judge model inference settings |
| `execution_backend` | No | `remote` | Code execution backend |
| `output_directory` | No | `results/local` | Directory where evaluation results are saved |

Generation and judge settings use the same structure:

| Field | Required | Default | Description |
|---|---|---|---|
| `model` | Yes | — | Model name |
| `runtime` | No | `ollama` | Inference runtime |
| `temperature` | No | `0.0` | Generation temperature |
| `max_tokens` | No | `null` | Maximum generated tokens |

### Example

```yaml
dataset: python-coding-gauntlet

# Use "all" or specify task IDs.
tasks: all

generation:
  model: qwen2.5-coder:7b
  runtime: ollama
  temperature: 0.0
  max_tokens: 1000

judge:
  model: qwen2.5:3b
  runtime: ollama
  temperature: 0.0
  max_tokens: 700

execution_backend: remote

output_directory: results/local
```

### Task selection

Use:

```yaml
tasks: all
```

to select every task in the dataset whose evaluation strategy is `hybrid`.

Alternatively, provide explicit task IDs:

```yaml
tasks:
  - function-implementation
  - string-processing
```

Every explicitly selected task must exist in the dataset and be configured for hybrid evaluation.

### Supported runtimes and execution

Current implementation constraints:

- Generation runtime: `ollama`
- Judge runtime: `ollama`
- Execution backend: `remote`

Although these fields are configurable, other runtime or backend values are not currently supported by the hybrid evaluation runner.

The remote execution worker must be running and reachable for code execution.

### Running a hybrid evaluation

```bash
python -m scripts.evaluation.run_hybrid_evaluation
```

The runner uses `examples/hybrid-evaluation/python-coding-gauntlet.yaml` by default.

To specify another configuration:

```bash
python -m scripts.evaluation.run_hybrid_evaluation --config examples/hybrid-evaluation/python-coding-gauntlet.yaml
```

Results are persisted to the configured output directory.

---

## RAG Experiments

RAG experiment configurations define the complete retrieval-augmented generation pipeline, from document loading through retrieval and answer evaluation.

The configuration is organized into nested sections.

### Configuration overview

| Section | Required | Default | Description |
|---|---|---|---|
| `dataset` | Yes | — | Document and query dataset paths |
| `implementation` | No | `native` | RAG implementation selection |
| `chunking` | No | Fixed-size defaults | Document chunking settings |
| `embeddings` | No | Ollama / `nomic-embed-text` | Embedding provider and model |
| `vector_store` | No | Qdrant | Vector storage configuration |
| `retrieval` | No | `top_k: 5` | Number of chunks retrieved per query |
| `generation` | No | Ollama / `qwen2.5:7b` | Answer generation settings |
| `evaluation` | No | Recall and reciprocal rank names | Retrieval evaluation configuration |

### Complete example

```yaml
name: basic-rag

models:
  - qwen2.5:7b

experiments:
  - type: rag
    config:
      implementation:
        framework: native

      dataset:
        documents_path: examples/rag/basic-rag/documents.jsonl
        queries_path: examples/rag/basic-rag/queries.jsonl

      chunking:
        strategy: fixed_size
        chunk_size: 500
        chunk_overlap: 50

      embeddings:
        provider: ollama
        model: nomic-embed-text

      vector_store:
        provider: qdrant
        collection_name: basic-rag
        persist_directory: data/vector_stores/basic-rag

      retrieval:
        top_k: 3

      generation:
        temperature: 0.0
        max_tokens: 300

      evaluation:
        metrics:
          - recall_at_k
          - reciprocal_rank
```

### Implementation

| Field | Required | Default | Description |
|---|---|---|---|
| `framework` | No | `native` | Implementation selection |

The current example uses the project's native Python implementation.

### Dataset

| Field | Required | Description |
|---|---|---|
| `documents_path` | Yes | Path to the document dataset |
| `queries_path` | Yes | Path to the query dataset |

The document dataset supplies the source content for indexing. The query dataset supplies evaluation questions and their relevant document labels.

### Chunking

| Field | Required | Default | Description |
|---|---|---|---|
| `strategy` | No | `fixed_size` | Chunking strategy |
| `chunk_size` | No | `500` | Target chunk size |
| `chunk_overlap` | No | `50` | Overlap between adjacent chunks |

Constraints:

- `strategy` must be a nonempty string.
- `chunk_size` must be a positive integer.
- `chunk_overlap` must be a nonnegative integer.
- `chunk_overlap` must be smaller than `chunk_size`.

### Embeddings

| Field | Required | Default | Description |
|---|---|---|---|
| `provider` | No | `ollama` | Embedding provider |
| `model` | No | `nomic-embed-text` | Embedding model |

The example uses Ollama with `nomic-embed-text`.

### Vector store

| Field | Required | Default | Description |
|---|---|---|---|
| `provider` | No | `qdrant` | Vector store provider |
| `collection_name` | No | `default` | Collection name |
| `persist_directory` | No | `data/vector_stores` | Local persistence directory |

The example uses Qdrant with local persistence.

### Retrieval

| Field | Required | Default | Description |
|---|---|---|---|
| `top_k` | No | `5` | Maximum number of retrieved chunks |

`top_k` must be a positive integer.

### Generation

| Field | Required | Default | Description |
|---|---|---|---|
| `provider` | No | `ollama` | Generation provider |
| `model` | No | `qwen2.5:7b` | Generation model |
| `temperature` | No | `0.0` | Generation temperature |
| `max_tokens` | No | `300` | Maximum generated tokens; `null` disables the limit |

The temperature must be finite and nonnegative. `max_tokens`, when specified, must be a positive integer.

### Evaluation

The evaluation section accepts a nonempty list of metric names:

```yaml
evaluation:
  metrics:
    - recall_at_k
    - precision_at_k
    - reciprocal_rank
    - ndcg_at_k
```

The implemented retrieval evaluator currently calculates all four metrics for every query:

| Metric | Description |
|---|---|
| `recall_at_k` | Fraction of relevant documents retrieved within the top K results |
| `precision_at_k` | Fraction of retrieved documents that are relevant |
| `reciprocal_rank` | Reciprocal of the rank of the first relevant result |
| `ndcg_at_k` | Normalized discounted cumulative gain, measuring ranking quality |

**Implementation note:** The `metrics` list is currently validated as configuration data but does not filter which metrics the evaluator calculates. All four metrics are calculated regardless of the list contents.

The RAG experiment also evaluates generated answers using lexical token precision, recall, and F1. These answer metrics are separate from the retrieval metric list.

### Running a RAG experiment

Run the default configuration:

```bash
python -m scripts.rag.evaluate_basic_rag
```

Or specify a configuration:

```bash
python -m scripts.rag.evaluate_basic_rag --config examples/rag/basic-rag.yaml
```

The runner resolves relative dataset paths from the repository root and persists experiment results under `results/local/` by default.

---

## Configuration Validation

Configuration files are loaded and validated before experiments execute.

Validation generally occurs at two levels:

1. **YAML structure validation:** Loaders check that the file exists, YAML syntax is valid, and required top-level structures are present.
2. **Configuration validation:** Dataclasses validate field types, required values, numeric ranges, and nested configuration objects.

Common validation errors include:

- Missing required fields.
- Empty model names, task IDs, or prompts.
- Duplicate model or task IDs.
- Invalid numeric values.
- Incorrect nested YAML structures.
- Unsupported experiment types, runtimes, or execution backends.

A configuration can pass basic field validation but still fail at runtime if it specifies a provider or implementation that the corresponding runner does not support.

When adding a new configuration option, update the relevant dataclass, loader, runtime behavior, tests, and documentation together.