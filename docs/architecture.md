# Architecture

Local LLM Evaluator is a local-first framework for benchmarking and evaluating language models across inference workloads, coding tasks, and retrieval-augmented generation (RAG) pipelines.

The architecture separates inference runtimes, experiment orchestration, workload-specific execution, evaluation, resource monitoring, and result persistence. This makes it possible to compare models and experiment configurations without tightly coupling the evaluation logic to a particular inference provider.

## High-Level Architecture

The project is organized around four primary workflows:

1. **Benchmarking:** Measures inference performance, reliability, and system resource consumption.
2. **Coding evaluation:** Evaluates generated code using deterministic test cases and optional LLM-based judging.
3. **Model comparison:** Runs coding evaluation across multiple models using a shared dataset and configuration.
4. **RAG evaluation:** Evaluates document retrieval and answer generation across configurable RAG pipelines.

The main architectural layers are:

| Layer                    | Responsibility                                                               |
| ------------------------ | ---------------------------------------------------------------------------- |
| Inference runtimes       | Provide a common interface for generating model responses                    |
| Experiment orchestration | Load experiment definitions, construct experiments, and coordinate execution |
| Benchmarking             | Measure inference performance and resource usage                             |
| Coding evaluation        | Generate, execute, and evaluate code                                         |
| RAG                      | Ingest, index, retrieve, generate, and evaluate answers                      |
| Execution backends       | Isolate and execute generated code                                           |
| Persistence              | Store experiment configurations, measurements, and results                   |

## Inference Runtime Abstraction

The `runtimes` package provides a common interface for model inference.

The central abstraction is `InferenceRuntime`, which defines a `generate()` method accepting a `GenerationRequest` and returning a `GenerationResult`.

A generation request contains:

- Model identifier
- Prompt
- Temperature
- Optional maximum generated tokens
- Optional response format

A generation result contains generated text and available inference measurements, including:

- Total client-observed duration
- Time to first token (TTFT)
- Prompt token count
- Generated token count
- Model load duration
- Prompt evaluation duration
- Generation duration
- Runtime-reported total duration

### Ollama Runtime

`OllamaRuntime` implements the inference interface using Ollama's HTTP generation API.

It consumes streamed responses and records the time at which the first generated content arrives. Runtime-provided duration measurements are converted from nanoseconds to seconds.

The implementation also normalizes common failures into `InferenceRuntimeError` categories, including connection failures, timeouts, HTTP errors, and invalid responses.

This separation allows benchmark and evaluation components to depend on the runtime interface rather than directly depending on Ollama's API.

Ollama is currently the implemented inference provider. Additional providers can be added by implementing `InferenceRuntime`.

## Experiment Orchestration

The `experiments` package provides the infrastructure for defining and coordinating experiment suites.

An experiment suite contains:

- A name
- A list of models
- A list of experiment definitions
- Type-specific configuration for each experiment

### Experiment Registry

The `ExperimentRegistry` maps experiment types to their implementations. This allows the orchestrator to resolve an experiment implementation from its configuration rather than hardcoding every experiment into the execution loop.

### Experiment Factory

`ExperimentFactory` constructs experiment instances and their dependencies.

Currently supported experiment types include:

- `benchmark`
- `rag`

Benchmark experiments receive a runtime instance and a benchmark configuration.

RAG experiments receive their RAG configuration and model identifier, then construct the configured RAG pipeline.

### Experiment Orchestrator

`ExperimentOrchestrator` coordinates execution across every model and experiment definition in a suite.

Execution is sequential:

1. Iterate through the configured models.
2. Iterate through the experiment definitions.
3. Resolve the implementation through the registry.
4. Construct the experiment through the factory.
5. Execute the experiment.
6. Record its status, duration, configuration, and results or error.

Each experiment receives a unique identifier and shares the suite identifier.

Failures are recorded in the suite results rather than preventing the orchestrator from attempting subsequent experiments.

Sequential execution is intentional: running workloads one at a time reduces interference between experiments and makes resource measurements easier to interpret.

## Benchmarking

The `benchmark` package measures inference performance and system resource consumption.

### Benchmark Execution

`BenchmarkRunner` accepts an inference runtime and an optional resource monitor.

For each configured benchmark:

1. Capture a pre-warmup resource snapshot.
2. Execute the requested warmup runs.
3. Capture a post-warmup resource snapshot.
4. Execute the measured iterations.
5. Collect inference results and resource statistics.
6. Record errors and warnings.

Warmup runs are excluded from measured iterations and resource monitoring.

Each measured iteration records its status, duration, generation result or error, and associated resource statistics.

### Performance Measurements

The benchmark captures available inference measurements such as:

- Time to first token
- Total request duration
- Generation duration
- Prompt and generated token counts
- Token throughput

The distinction between client-observed duration and runtime-reported duration is important. Client-observed measurements include the time spent communicating with the inference service, while runtime measurements are supplied by the provider.

### Resource Monitoring

`ResourceMonitor` collects system resource measurements during benchmark execution.

The monitoring infrastructure supports:

- GPU memory usage
- GPU utilization
- System RAM usage
- Resource snapshots
- Periodic resource sampling
- Aggregated resource statistics

Resource monitoring is best-effort. If monitoring fails, the benchmark records warnings rather than necessarily failing the inference experiment.

## Coding Evaluation

The `evaluation` package implements code-generation evaluation using datasets, inference runtimes, execution backends, and scoring components.

### Evaluation Pipeline

The general coding evaluation workflow is:

1. Load dataset metadata and task definitions.
2. Construct prompts from task descriptions.
3. Generate candidate code using the configured inference runtime.
4. Extract generated code from the model response.
5. Submit code to an execution backend.
6. Run deterministic test cases.
7. Calculate evaluation results.
8. Optionally apply LLM-based judging.
9. Persist and report the results.

Datasets use YAML metadata and JSONL task definitions. This separates dataset-level information from individual evaluation tasks.

### Deterministic Evaluation

Deterministic evaluation executes generated code against predefined test cases.

Results include execution information and test outcomes, allowing models to be compared based on functional correctness rather than generation speed or subjective quality alone.

### LLM-as-a-Judge

The judge evaluates qualitative aspects of generated solutions using a separate model inference request.

The evaluation framework supports rubric-based scoring, with criteria scored on a 1–5 scale.

Judge-based evaluation is useful for characteristics that are difficult to measure through deterministic tests alone, such as clarity and implementation quality.

### Hybrid Evaluation

Hybrid evaluation combines deterministic execution results with LLM-based judging.

Deterministic results can constrain the judge's score to prevent a solution that fails functional tests from receiving an unjustifiably high overall evaluation.

The current safeguards include:

- All deterministic tests pass: no score adjustment.
- Some tests fail: the overall score is capped at 3/5.
- No tests pass or execution fails: the overall score is capped at 1/5.

These constraints apply to the designated scoring criteria; qualitative criteria are not automatically modified.

## Code Execution Architecture

Generated code must be executed in an isolated environment rather than directly inside the evaluator process.

The `execution` package defines a common execution backend interface and request/result models.

### Remote Execution Backend

`RemoteExecutionBackend` submits code to a separate HTTP worker.

The evaluator sends an execution request containing the generated code and optional standard input. The worker returns standard output, standard error, exit code, execution duration, and timeout status.

The evaluator communicates with the worker through:

- `GET /api/v1/health`
- `POST /api/v1/execute`

Requests to the execution endpoint require a shared secret supplied through the `X-Worker-Token` header.

### Docker Execution Worker

The `worker` package exposes a FastAPI application that uses `DockerExecutionBackend` to execute submitted code.

The worker includes several safeguards:

- Shared-token authentication
- Request-body size limits
- Code and standard-input size limits
- A maximum of two concurrent executions
- Structured execution responses

The worker is a separate service. It can run on the same machine as the evaluator or on another machine reachable over the network.

The evaluator's worker URL and shared token are configured through:

- `LLM_EVAL_WORKER_URL`
- `LLM_EVAL_WORKER_TOKEN`

The worker defaults to `http://127.0.0.1:8765` when no URL is configured.

## Retrieval-Augmented Generation (RAG)

The `rag` package implements a configurable RAG pipeline using native Python components.

The pipeline is organized into separate stages:

1. **Document loading:** Reads supported document formats and extracts text and metadata.
2. **Ingestion:** Converts source documents into a common internal representation.
3. **Chunking:** Splits documents into smaller passages using configurable strategies.
4. **Embeddings:** Converts chunks and queries into vector representations.
5. **Indexing:** Stores document chunks and embeddings in a vector store.
6. **Retrieval:** Searches for relevant chunks using a query embedding.
7. **Generation:** Produces an answer using the retrieved context.
8. **Evaluation:** Measures retrieval quality and answer overlap with reference answers.
9. **Persistence:** Saves experiment configuration, metrics, and results.

### Provider Abstractions

RAG components are separated by responsibility, including:

- Document loaders
- Chunking strategies
- Embedding providers
- Vector stores
- Retrieval components
- Generation components
- Evaluation metrics

The current example uses Ollama for embeddings and generation and Qdrant as its vector store.

### Retrieval Evaluation

The current retrieval evaluation includes:

- Recall@K
- Precision@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (NDCG)

These metrics measure whether relevant documents are retrieved and how highly they are ranked.

### Answer Evaluation

The current answer evaluation includes lexical token-based precision, recall, and F1.

These metrics compare generated answers with reference answers based on token overlap. They are useful for measuring lexical similarity but do not independently establish semantic correctness, faithfulness, or factual accuracy.

Semantic evaluation and RAG-specific LLM judging remain areas for future development.

## Result Persistence

Experiment results are represented using structured models and serialized to JSON.

The project separates local experiment output from intentionally published results:

```text
results/
├── local/
└── published/
```

- `results/local/` contains machine-specific experiment output and is ignored by Git.
- `results/published/` contains curated results intended to be tracked and shared.

RAG experiments also persist their configured pipeline details, retrieval measurements, answer evaluation results, and execution metadata.

## Design Principles

The architecture follows several principles:

**Local-first execution**

Inference and evaluation are designed to run using locally hosted models and services without requiring paid inference APIs.

**Provider independence**

Evaluation and benchmark logic depend on abstractions rather than directly depending on a particular inference provider.

**Separation of concerns**

Inference, execution, evaluation, monitoring, orchestration, and persistence are distinct responsibilities.

**Reproducibility**

Experiment configurations, dataset definitions, model identifiers, and execution metadata are retained with results.

**Measurement transparency**

Client-observed measurements, runtime-reported metrics, and system resource measurements are kept distinguishable.

**Extensibility**

New runtimes, experiment types, datasets, evaluation metrics, and execution backends can be added without redesigning the entire framework.
