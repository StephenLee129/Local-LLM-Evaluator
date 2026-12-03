# Local LLM Evaluator

A local-first benchmarking and evaluation platform for comparing open-source large language models across inference runtimes, configurations, workloads, and hardware environments.

The goal is to help answer:

> Given the hardware, requirements, and constraints of a particular application, which open-source model should I use, and why?

Rather than producing a generic model leaderboard, this project evaluates the tradeoffs between model quality, inference performance, resource consumption, and reliability across different workloads.

The project uses local inference through Ollama and open-source models. It is designed to avoid dependence on paid model APIs.

## Project Goals

The evaluator focuses on four primary dimensions:

- **Quality:** Task-specific correctness and output quality.
- **Performance:** Time to first token (TTFT), total latency, and generation throughput.
- **Resource Usage:** GPU memory, system RAM, and GPU utilization.
- **Reliability:** Success rates, errors, timeouts, and consistency across repeated executions.

These dimensions are evaluated independently rather than blindly combined into a single score. The goal is to provide application-specific recommendations that explain the tradeoffs behind model selection.

## Architecture

The project separates three important dimensions:

- **Models:** Qwen, DeepSeek, Gemma, StarCoder, and other open-source models.
- **Inference Runtimes:** Ollama initially, with an architecture designed to support additional inference engines.
- **Configurations:** Temperature, maximum tokens, quantization, context length, GPU offloading, and other inference settings.

This separation makes it possible to compare models across runtimes without coupling evaluation logic to a particular inference engine.

### Experiment Framework

A YAML-driven experiment framework provides a reusable way to define and execute benchmark experiments.

Configurations define:

- Which models to evaluate.
- Which experiment types to execute.
- Experiment-specific parameters and workloads.

The Python implementation determines how each experiment runs, while the orchestrator coordinates execution, captures results, and isolates experiment failures.

Experiments currently execute sequentially. This avoids concurrent workloads contaminating hardware measurements, particularly when evaluating models on resource-constrained GPUs.

### Benchmark Pipeline

1. **Request Configuration:** Define the model, runtime, prompt, and inference parameters.
2. **Inference:** Execute warmup and measured requests through a common runtime interface.
3. **Measurement:** Capture client-observed latency and runtime-provided inference metrics.
4. **Resource Monitoring:** Capture GPU and system memory measurements during execution.
5. **Failure Handling:** Record unsuccessful requests without terminating the entire benchmark.
6. **Analysis:** Calculate statistical summaries and reliability metrics.
7. **Environment Collection:** Capture hardware and software environment metadata.
8. **Persistence:** Serialize experiment executions into structured JSON results.

### Model Quality Evaluation Pipeline

Quality evaluation uses a separate workflow from performance benchmarking.

The evaluator supports three evaluation strategies:

| Strategy | Purpose |
|---|---|
| Deterministic | Compare generated outputs against predefined expected results. |
| LLM-as-a-judge | Evaluate responses against weighted qualitative rubrics. |
| Hybrid | Combine deterministic execution results with rubric-based evaluation. |

The evaluation workflow:

1. **Dataset Loading:** Load dataset metadata from YAML and individual tasks from JSONL.
2. **Prompt Construction:** Build generation prompts without exposing expected outputs or test cases.
3. **Code Generation:** Generate responses through the configured inference runtime.
4. **Code Extraction:** Extract generated Python implementations where execution is required.
5. **Code Execution:** Submit generated code to an execution backend.
6. **Deterministic Evaluation:** Execute test cases and compare actual outputs with expected outputs.
7. **LLM Evaluation:** Evaluate generated responses against task-specific weighted rubrics.
8. **Result Collection:** Preserve generated responses, code, execution information, judge scores, and individual test outcomes.
9. **Reporting:** Calculate task-level and dataset-level metrics.

Generated code is executed through an execution backend rather than directly in the evaluator process. The development workflow supports local Docker execution and a remote Docker worker, allowing inference and evaluation orchestration to run separately from code execution.

### LLM-as-a-Judge

For tasks where deterministic expected outputs are unsuitable, the evaluator supports rubric-based LLM-as-a-judge evaluation.

Each task defines a rubric containing:

- A criterion name.
- A description of the expected quality.
- A relative criterion weight.
- An optional deterministic-evidence requirement.

Individual criteria receive integer scores on a five-point scale.

| Score | Interpretation |
|---|---|
| 1 | Very poor |
| 2 | Poor |
| 3 | Adequate |
| 4 | Good |
| 5 | Excellent |

Criterion weights are used to calculate a weighted overall score.

The initial implementation uses a five-point scale as a practical balance between interpretability and rating granularity. It is not assumed to be universally more accurate than other scoring ranges. Judge calibration and consistency remain areas for future validation.

### Hybrid Evaluation and Deterministic Score Constraints

Hybrid evaluation provides both deterministic execution evidence and qualitative judge assessment.

The judge receives execution information, including test outcomes, expected and actual outputs, execution errors, and other relevant diagnostics.

Deterministic test results provide authoritative evidence for functional correctness, while the judge independently evaluates qualitative aspects such as code quality and explanation.

An additional scoring safeguard prevents the judge from assigning unjustifiably high scores to criteria explicitly marked as requiring deterministic evidence.

Current constraints:

| Deterministic outcome | Maximum criterion score |
|---|---:|
| All tests pass | No adjustment |
| Some tests fail | 3/5 |
| No tests pass or execution fails | 1/5 |

Only flagged rubric criteria are constrained. Qualitative criteria remain unchanged.

This approach reduces the impact of judge hallucinations and inconsistent assessments when execution results directly contradict a claimed implementation's correctness.

### Retrieval-Augmented Generation (RAG)

RAG is implemented as a first-class workload in the evaluator.

The goal is to evaluate complete RAG pipelines while independently measuring the effects of document ingestion, chunking, embedding models, vector stores, retrieval configurations, generation models, and implementation frameworks.

RAG is treated as a workload rather than a standalone application. The same datasets and evaluation criteria are intended to be reusable across different implementations, including native Python, LangChain, and LangGraph. The current implementation focuses on a native Python pipeline.

#### Implemented RAG Pipeline

The RAG workflow is divided into three major stages.

**1. Document ingestion and indexing**

1. Load source documents from supported formats.
2. Extract and normalize document content.
3. Convert extracted content into a common document representation.
4. Split documents into chunks.
5. Generate embeddings using a configurable embedding provider.
6. Store embeddings, chunk content, and source metadata in a vector store.

The current implementation supports local Qdrant storage. Indexing and retrieval are separate components, although experiment runs currently create their own collections and persistence directories rather than reusing a shared index across runs.

**2. Retrieval and generation**

1. Convert evaluation queries into embeddings.
2. Retrieve relevant document chunks using vector similarity search.
3. Preserve retrieval scores and source metadata.
4. Construct prompts using retrieved context.
5. Generate answers through a configurable generation provider.
6. Preserve retrieval results, generation metrics, and outputs.

The generator can consume an existing retrieval result, avoiding a second retrieval operation within the same experiment.

**3. Evaluation**

- Measure retrieval quality independently from answer generation.
- Capture retrieval and generation results.
- Preserve retrieved chunks and source document references.
- Record generation performance and token-related metrics where available.

The current `RAGEvaluator` focuses on retrieval quality. Generation outputs are captured, but answer-quality evaluation—including faithfulness, answer relevance, and context relevance—is not yet implemented.

#### Document Format Support

The ingestion layer supports multiple source formats:

| Format | Extraction |
|---|---|
| TXT | Plain-text extraction |
| Markdown | Text extraction |
| PDF | Text extraction |
| DOCX | Document text extraction |
| CSV | Tabular extraction |
| XLSX | Spreadsheet extraction |

Format-specific extractors produce the same canonical `RAGDocument` representation. Downstream chunking, embedding, storage, and retrieval components do not need to depend on the original file format.

Source metadata is preserved where applicable. OCR for scanned PDFs and image-heavy document extraction remain possible future extensions.

#### RAG Components

The implemented RAG architecture includes:

- **Configuration:** RAG experiment, dataset, chunking, embedding, vector-store, retrieval, and generation settings.
- **Document models and loaders:** Represent and validate documents, queries, datasets, and chunks.
- **Ingestion:** Extract content from supported file formats into canonical documents.
- **Chunking:** Split documents into passages with configurable overlap.
- **Embedding providers:** Generate vectors independently of generation runtimes.
- **Vector stores:** Persist vectors and support similarity search behind a provider-independent interface.
- **Indexing:** Coordinate document ingestion, chunking, embedding, and storage.
- **Retrieval:** Embed queries and return relevant chunks with scores and source metadata.
- **Generation:** Construct context-aware prompts and call the configured generation provider.
- **Evaluation:** Measure retrieval quality independently from answer generation.
- **Experiment integration:** Execute RAG workloads through the generic experiment architecture.

#### RAG Design Principles

- **Provider independence:** Embedding providers, vector stores, and generation providers should be independently replaceable.
- **Framework independence:** RAG is the workload; native Python, LangChain, and LangGraph are alternative implementations.
- **Reusable indexing:** Index creation should be independent of individual query runs and generation model comparisons.
- **Source traceability:** Retrieved chunks retain references to their original documents and source metadata.
- **Separation of concerns:** Extraction, chunking, embeddings, storage, retrieval, generation, and evaluation remain independently testable.
- **Local-first execution:** Initial implementations use local models and infrastructure without requiring paid APIs.

#### Current RAG Implementation Status

**Implemented:**

- [x] RAG configuration models.
- [x] Document, query, dataset, and chunk data models.
- [x] JSONL document and query loading with validation.
- [x] Fixed-size character-based chunking with configurable overlap.
- [x] Framework-independent embedding provider abstraction.
- [x] Ollama embedding provider.
- [x] Batch embedding generation and embedding response validation.
- [x] Local embedding verification using `nomic-embed-text`.
- [x] Qdrant vector store abstraction and local persistence.
- [x] Vector collection management and similarity search.
- [x] Multi-format document ingestion: TXT, Markdown, PDF, DOCX, CSV, and XLSX.
- [x] Indexing pipeline.
- [x] Retrieval pipeline and retrieval result models.
- [x] Retrieval evaluation metrics and result models.
- [x] Generation provider abstraction.
- [x] Ollama generation provider.
- [x] Context-grounded prompt construction.
- [x] RAG generation using existing retrieval results.
- [x] RAG experiment integration with the generic experiment architecture.
- [x] YAML-driven RAG experiment configuration.
- [x] Structured indexing, retrieval, evaluation, and generation results.
- [x] RAG tests covering the pipeline and its components.

The initial sample dataset uses fictional Asteria Space Research documents and evaluation queries. A local Ollama embedding smoke test generated consistent 768-dimensional embeddings using `nomic-embed-text`.

The RAG test suite has passed 417 tests.

**Current limitations and future work:**

- Answer-quality evaluation, including faithfulness and answer relevance.
- LLM-as-a-judge evaluation for RAG answers.
- Hybrid retrieval and metadata filtering.
- Reranking strategies.
- Streaming generation.
- Additional embedding, vector-store, and generation providers.
- Shared persistent indexes across experiment runs.
- LangChain and LangGraph implementations.
- Larger and more diverse RAG evaluation datasets.

## Implemented Features

### Inference Runtime Abstraction

- Common interface for inference runtimes.
- Initial Ollama runtime implementation.
- Structured generation requests and responses.
- Runtime-independent error handling with categorized exceptions.
- Streaming response processing and inference metric collection.

### Benchmark Execution

- Configurable warmup runs and measured iterations.
- Individual measurement tracking.
- Failure-aware execution.
- Separate tracking of successful and failed iterations.
- Sequential experiment execution through the YAML-driven orchestrator.

### Performance and Reliability Analysis

- Mean, median, minimum, maximum, and standard deviation.
- Client-observed inference latency.
- Time to first token.
- Model loading and prompt evaluation durations.
- Generation duration and tokens per second.
- Success and failure rates.
- Failed request duration statistics.
- Error counts grouped by category.
- Longest consecutive failure sequence.
- Failure recovery and consecutive-failure transition analysis.

### Hardware Monitoring and Profiling

- GPU VRAM usage.
- GPU utilization.
- System RAM usage and availability.
- Periodic resource sampling during inference.
- Initial and final resource snapshots.
- Pre-warmup and post-warmup resource profiling.
- Per-iteration resource statistics.
- Graceful handling of unavailable monitoring capabilities.

Hardware monitoring is best-effort. Unavailable hardware information generates warnings rather than preventing benchmark execution.

### Environment Metadata

- Operating system and Python version.
- CPU information.
- Total system RAM.
- NVIDIA GPU model, VRAM capacity, and driver version.

### YAML-Driven Experiment Execution

- Reusable experiment suite configurations.
- Multiple model definitions per suite.
- Multiple experiment definitions per suite.
- Experiment-specific configuration validation.
- Experiment registration and factory-based construction.
- Sequential orchestration with per-experiment failure isolation.
- Shared experiment result metadata with experiment-specific result payloads.

### Model Quality Evaluation

- Dataset metadata and task loading from YAML and JSONL.
- Dataset and task validation.
- Structured Python code-generation evaluation tasks.
- Prompt construction that excludes test cases and expected outputs.
- Ollama-based code generation through the runtime abstraction.
- Generated-code extraction and cleanup.
- Test harness generation and individual test-case evaluation.
- Execution through local Docker or remote execution backends.
- Handling of generation failures, execution errors, timeouts, and malformed results.
- Preservation of generated code and execution details in task results.
- Deterministic, LLM-as-a-judge, and hybrid evaluation strategies.
- Weighted rubric scoring.
- Execution-aware judge prompts.
- Deterministic evidence-based score constraints.
- Task-level and dataset-level evaluation metrics.
- Detailed failure reporting.

The initial evaluation implementation focuses on Python code-generation tasks while retaining a language field for future language support.

### Model Comparison

- YAML-driven multi-model comparison configuration.
- Sequential evaluation across multiple models.
- Shared dataset, generation parameters, and judge configuration.
- Per-model task and test-case results.
- Judge score summaries.
- Generation and evaluation duration reporting.
- GPU and system memory measurements.
- Structured JSON result persistence.

### Code Execution Infrastructure

- Common execution backend interface.
- Local Docker execution backend.
- Remote execution backend using an HTTP worker service.
- Docker-based execution on the remote worker.
- Configurable worker URL and authentication token.
- Execution timeouts and structured execution results.
- Bounded execution output capture.

The execution infrastructure separates model inference from generated-code execution. This allows the evaluator to use a machine with an available inference runtime while delegating code execution to a separate machine with Docker.

### RAG Evaluation Infrastructure

- Canonical document and chunk models.
- Multi-format document ingestion.
- Configurable chunking.
- Ollama embedding provider.
- Qdrant vector storage.
- Reusable indexing and retrieval components.
- Retrieval evaluation.
- Ollama-based context-grounded generation.
- Generic experiment framework integration.
- Structured RAG result persistence.

### JSON Persistence

Benchmark and evaluation executions are saved as structured JSON documents.

Results preserve relevant execution metadata, including:

- Execution identifiers and UTC timestamps.
- Dataset and model information.
- Generation configuration.
- Generated responses and code.
- Individual test-case outcomes.
- Judge scores and explanations.
- Performance and reliability metrics.
- Resource monitoring data.
- Execution errors and warnings.

Local experiment results are separated from curated published results.

## Benchmark Results

### Initial Benchmark Baseline

The initial benchmark uses Qwen2.5-Coder 7B through Ollama.

| Configuration | Value |
|---|---|
| Model | Qwen2.5-Coder 7B |
| Runtime | Ollama |
| GPU | NVIDIA RTX 3080 10GB |
| System RAM | 32GB |
| Workload | Basic code generation |
| Warmup runs | 2 |
| Measured iterations | 5 |
| Temperature | 0.0 |

| Metric | Mean |
|---|---:|
| Client latency | 426.3 ms |
| Time to first token | 37.5 ms |
| Generation duration | 387.3 ms |
| Generation throughput | 126.55 tokens/sec |
| Runtime total duration | 400.4 ms |
| Success rate | 100% |

All five measured requests completed successfully.

These results establish an initial baseline, not a comparative model ranking.

### Sustained Inference Stress Test

A separate 100-iteration benchmark was executed using the YAML experiment framework to validate sustained inference, resource monitoring, reliability analysis, and result persistence.

| Configuration | Value |
|---|---|
| Model | Qwen2.5-Coder 7B |
| Runtime | Ollama |
| GPU | NVIDIA RTX 3080 10GB |
| System RAM | 32GB |
| Warmup runs | 2 |
| Measured iterations | 100 |
| Maximum generated tokens | 300 |
| Temperature | 0.0 |
| Total execution time | 247.76 seconds |

#### Performance

| Metric | Mean |
|---|---:|
| Client latency | 2.394 sec |
| Time to first token | 29.36 ms |
| Generation throughput | 127.18 tokens/sec |

Client-observed latency had a standard deviation of approximately 47 ms, indicating relatively consistent performance across repeated requests.

#### Reliability

| Metric | Result |
|---|---:|
| Total iterations | 100 |
| Successful iterations | 100 |
| Failed iterations | 0 |
| Success rate | 100% |
| Failure rate | 0% |
| Longest consecutive failures | 0 |

#### Resource Usage

| Measurement | Pre-warmup | Post-warmup |
|---|---:|---:|
| GPU memory | 2,089.84 MB | 6,856.65 MB |
| GPU utilization | 0% | 97% |
| System RAM used | 12,856.68 MB | 13,657.67 MB |
| System RAM available | 19,037.21 MB | 18,236.21 MB |

During measured inference:

- Average GPU memory usage was approximately 6.89 GB.
- Average GPU utilization was approximately 94.7%.
- Average system RAM usage was approximately 13.75 GB.
- No obvious progressive memory accumulation or sustained performance degradation was observed.

Resource snapshots represent system-wide measurements, not exclusively model-attributed memory usage.

This experiment validates sustained sequential inference and resource collection. It does not evaluate concurrent inference, task correctness, or actual runtime failure and recovery.

## Model Evaluation Results

### Python Basics — Initial Evaluation

An initial end-to-end evaluation used the `python-basics` dataset and Qwen2.5-Coder 7B through Ollama.

| Configuration | Value |
|---|---|
| Dataset | python-basics |
| Dataset version | 1.0.0 |
| Model | Qwen2.5-Coder 7B |
| Tasks | 10 |
| Test cases | 60 |

| Metric | Result |
|---|---:|
| Tasks passed | 10/10 |
| Test cases passed | 60/60 |
| Task accuracy | 100% |
| Test-case accuracy | 100% |
| Generation duration | 4.87 sec |
| Remote execution duration | 13.61 sec |
| Total evaluation duration | 20.62 sec |

All ten tasks passed every test case.

This was an initial result on a relatively small deterministic dataset, not a general measure of coding ability.

### Python Coding Gauntlet — Nine-Model Comparison

The latest comparison evaluates nine local code-generation models using the `python-coding-gauntlet` dataset.

| Configuration | Value |
|---|---|
| Dataset | python-coding-gauntlet |
| Dataset version | 1.2.0 |
| Tasks | 5 |
| Hybrid tasks | 3 |
| LLM-as-a-judge tasks | 2 |
| Deterministic test cases | 13 |
| Temperature | 0.0 |
| Maximum generation tokens | 1,000 |
| Judge model | qwen2.5:3b |
| Inference runtime | Ollama |
| Execution backend | Remote Docker worker |
| Total comparison duration | 287.04 seconds |

The comparison ran on an NVIDIA RTX 3080 10GB system with approximately 32GB of RAM.

#### Models Evaluated

- Qwen2.5-Coder 1.5B
- Qwen2.5-Coder 3B
- Qwen2.5-Coder 7B
- DeepSeek-Coder 1.3B
- DeepSeek-Coder 6.7B
- StarCoder2 3B
- StarCoder2 7B
- CodeGemma 2B
- Yi-Coder 1.5B

#### Comparison Results

| Model | Tasks passed | Tests passed | Tasks judged | Average judge score |
|---|---:|---:|---:|---:|
| Qwen2.5-Coder 1.5B | 3/5 | 4/13 | 5/5 | 3.27/5 |
| Qwen2.5-Coder 3B | 3/5 | 8/13 | 4/5 | 3.39/5 |
| Qwen2.5-Coder 7B | 4/5 | 13/13 | 4/5 | 3.91/5 |
| DeepSeek-Coder 1.3B | 2/5 | 5/13 | 4/5 | 3.29/5 |
| DeepSeek-Coder 6.7B | 3/5 | 4/13 | 5/5 | 3.21/5 |
| StarCoder2 3B | 2/5 | 5/13 | 4/5 | 2.81/5 |
| StarCoder2 7B | 1/5 | 0/13 | 4/5 | 2.65/5 |
| CodeGemma 2B | 1/5 | 0/13 | 3/5 | 2.90/5 |
| Yi-Coder 1.5B | 4/5 | 9/13 | 4/5 | 3.84/5 |

Task pass counts reflect the evaluator's combined task-level success reporting. A task may have passing deterministic tests but still not be counted as passed if its judge evaluation fails.

Average judge scores include successfully evaluated tasks only. Models with judge errors therefore have fewer judged tasks, and their averages should be interpreted accordingly.

#### Generation Performance

| Model | Generation time | Average generation per task |
|---|---:|---:|
| Qwen2.5-Coder 1.5B | 11.87 sec | 2.37 sec |
| Qwen2.5-Coder 3B | 23.98 sec | 4.80 sec |
| Qwen2.5-Coder 7B | 26.66 sec | 5.33 sec |
| DeepSeek-Coder 1.3B | 9.04 sec | 1.81 sec |
| DeepSeek-Coder 6.7B | 43.00 sec | 8.60 sec |
| StarCoder2 3B | 24.70 sec | 4.94 sec |
| StarCoder2 7B | 23.91 sec | 4.78 sec |
| CodeGemma 2B | 19.37 sec | 3.87 sec |
| Yi-Coder 1.5B | 13.58 sec | 2.72 sec |

Generation time measures model generation across the five tasks. It does not include the entire evaluation duration.

#### Key Observations

- **Qwen2.5-Coder 7B** achieved the strongest deterministic result, passing all 13 test cases, with a 3.91/5 average judge score across successfully judged tasks.
- **Yi-Coder 1.5B** achieved 9/13 deterministic tests and a 3.84/5 average judge score.
- **Qwen2.5-Coder 3B** passed 8/13 deterministic tests, demonstrating that a smaller model can still perform reasonably well on this workload.
- **StarCoder2 7B** and **CodeGemma 2B** passed none of the deterministic tests in this comparison.
- **DeepSeek-Coder 1.3B** had the shortest total generation time at 9.04 seconds, but passed only 5/13 deterministic tests.

These findings illustrate why model selection should consider multiple dimensions rather than relying exclusively on model size, inference speed, or judge scores.

#### Deterministic Scoring Safeguard Validation

The comparison also validated the deterministic evidence safeguard.

| Model | Task | Tests passed | Functional criterion score |
|---|---|---:|---:|
| Qwen2.5-Coder 1.5B | log-analyzer | 0/5 | 1/5 |
| Qwen2.5-Coder 1.5B | lru-cache | 0/4 | 1/5 |
| DeepSeek-Coder 1.3B | debug-off-by-one | 1/4 | 3/5 |
| Qwen2.5-Coder 7B | log-analyzer | 5/5 | 4/5 |
| Yi-Coder 1.5B | log-analyzer | 5/5 | 4/5 |

Qualitative rubric criteria remained unaffected by the safeguard.

The results demonstrate that deterministic evidence can prevent the judge from assigning high functional-correctness scores to implementations that fail their tests.

#### Comparison Limitations

The experiment is an initial comparative evaluation, not a definitive model ranking.

Known limitations include:

- The dataset contains only five tasks and 13 deterministic test cases.
- The evaluation focuses on Python code generation.
- Results come from one hardware environment and one inference runtime.
- Judge responses can contain malformed JSON, unexpected criterion names, duplicate criteria, or scores outside the allowed range.
- Judge failures can reduce the number of successfully evaluated tasks.
- Some model outputs fail code extraction or execution.
- The retry-logic and complexity-analysis tasks use LLM-as-a-judge rather than deterministic execution.
- The debug-off-by-one task requests invalid chunk-size handling, but its current deterministic test cases do not explicitly test that behavior.
- The comparison does not establish performance across repeated independent runs or different hardware configurations.

The results should be treated as a reproducible initial experiment rather than a universal ranking of these models.

The comparison configuration is available at:

`examples/comparison/python-coding-gauntlet.yaml`

The dataset is stored under:

`evaluation/datasets/python-coding-gauntlet/`

## Project Structure

```text
local-llm-evaluator/
├── benchmark/
│   ├── analysis.py
│   ├── environment.py
│   ├── models.py
│   ├── monitoring.py
│   ├── persistence.py
│   ├── run.py
│   └── runner.py
├── evaluation/
│   ├── datasets/
│   │   └── python-coding-gauntlet/
│   │       ├── metadata.yaml
│   │       └── tasks.jsonl
│   ├── dataset_loader.py
│   ├── harness.py
│   ├── judge.py
│   ├── models.py
│   ├── results.py
│   └── runner.py
├── execution/
│   ├── base.py
│   ├── docker_runner.py
│   ├── models.py
│   └── remote_runner.py
├── experiments/
│   ├── base.py
│   ├── benchmark.py
│   ├── benchmark_config.py
│   ├── config_loader.py
│   ├── factory.py
│   ├── models.py
│   ├── orchestrator.py
│   ├── persistence.py
│   ├── registry.py
│   ├── run.py
│   ├── run_evaluation.py
│   └── run_model_comparison.py
├── monitoring/
├── rag/
│   ├── chunking/
│   │   ├── fixed_size.py
│   │   └── models.py
│   ├── documents/
│   │   ├── loader.py
│   │   └── models.py
│   ├── embeddings/
│   │   ├── base.py
│   │   ├── models.py
│   │   └── ollama.py
│   ├── evaluation/
│   │   ├── evaluator.py
│   │   ├── metrics.py
│   │   └── models.py
│   ├── experiments/
│   │   ├── experiment.py
│   │   └── models.py
│   ├── generation/
│   │   ├── base.py
│   │   ├── generator.py
│   │   ├── models.py
│   │   └── ollama.py
│   ├── indexing/
│   │   ├── indexer.py
│   │   └── models.py
│   ├── ingestion/
│   │   ├── base.py
│   │   ├── document_types/
│   │   │   ├── csv.py
│   │   │   ├── docx.py
│   │   │   ├── excel.py
│   │   │   ├── markdown.py
│   │   │   ├── pdf.py
│   │   │   └── text.py
│   │   └── models.py
│   ├── retrieval/
│   │   ├── models.py
│   │   └── retriever.py
│   ├── vector_stores/
│   │   ├── base.py
│   │   ├── models.py
│   │   └── qdrant.py
│   └── config.py
├── runtimes/
│   ├── base.py
│   └── ollama.py
├── worker/
│   ├── app.py
│   ├── middleware.py
│   └── models.py
├── examples/
│   ├── benchmark/
│   ├── comparison/
│   └── hybrid-evaluation/
├── tests/
│   ├── benchmark/
│   ├── evaluation/
│   ├── execution/
│   ├── experiments/
│   ├── monitoring/
│   ├── rag/
│   └── runtimes/
├── results/
│   ├── local/
│   └── published/
├── requirements.txt
└── README.md
```

## Getting Started

### Requirements

- Python 3.12+
- Ollama
- A locally available Ollama model
- NVIDIA GPU recommended for GPU resource monitoring
- Docker on the machine running the code execution worker when using remote execution

### Installation

Clone the repository:

```bash
git clone https://github.com/StephenLee129/Local-LLM-Evaluator.git
cd Local-LLM-Evaluator
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows Git Bash:

```bash
source .venv/Scripts/activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Pull the initial generation and judge models:

```bash
ollama pull qwen2.5-coder:7b
ollama pull qwen2.5:3b
```

For the initial RAG embedding configuration, pull the embedding model:

```bash
ollama pull nomic-embed-text
```

### Run a Benchmark Experiment

Ensure Ollama is running, then execute an example YAML experiment suite:

```bash
python -m experiments.run examples/benchmark/basic-code-generation.yaml
```

To run the sustained inference stress test:

```bash
python -m experiments.run examples/benchmark/stress-test.yaml
```

Benchmark experiment results are saved under `results/local/`.

### Run a Model Evaluation

The evaluation runner executes the configured dataset:

```bash
python -m experiments.run_evaluation
```

The runner uses Ollama to generate code and an execution backend to execute deterministic tests.

### Run a Model Comparison

Configure the models and generation parameters in:

`examples/comparison/python-coding-gauntlet.yaml`

Run the comparison:

```bash
python -m experiments.run_model_comparison examples/comparison/python-coding-gauntlet.yaml
```

The comparison runner loads the selected dataset, evaluates each configured model sequentially, and saves a timestamped JSON result under `results/local/`.

### Run a RAG Experiment

RAG experiments are configured through the RAG experiment configuration and executed through the generic experiment architecture.

The RAG pipeline uses:

- Ollama for embeddings and generation.
- Qdrant for vector storage.
- Configurable document ingestion and chunking.
- Retrieval evaluation and structured experiment results.

Use a RAG experiment configuration from the repository's examples and ensure the configured Ollama embedding and generation models are available locally.

### Configure the Remote Execution Worker

The development setup runs inference and evaluation orchestration on the desktop while delegating generated-code execution to a separate machine running Docker.

On the worker machine:

1. Install Docker Desktop and ensure its Docker engine is running.
2. Clone the repository and install the Python dependencies.
3. Create and activate a virtual environment.
4. Configure the shared authentication token.
5. Start the worker.

For example, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

$env:LLM_EVAL_WORKER_TOKEN = "<shared-secret>"

python -m uvicorn worker.app:app --host 0.0.0.0 --port 8765
```

On the desktop evaluator machine, configure the same authentication token and the worker's reachable network address:

```powershell
$env:LLM_EVAL_WORKER_URL = "http://<worker-address>:8765"
$env:LLM_EVAL_WORKER_TOKEN = "<shared-secret>"
```

The worker exposes:

- `GET /api/v1/health` — reports worker availability and execution backend.
- `POST /api/v1/execute` — accepts code execution requests and requires the `X-Worker-Token` authentication header.

The worker uses Docker to isolate generated-code execution. It currently permits up to two concurrent executions and enforces request and input-size limits.

The worker URL defaults to `http://127.0.0.1:8765` when `LLM_EVAL_WORKER_URL` is not set. The authentication token must be configured on both machines and must match.

Once the worker is running and reachable, execute the evaluation or comparison from the desktop.

### Run Tests

Run the complete test suite:

```bash
python -m pytest -v
```

To run the RAG test suite independently:

```bash
python -m pytest tests/rag/ -v
```

## Roadmap

### Phase 1 — Benchmarking Foundation

- [x] Runtime abstraction and initial Ollama integration.
- [x] Benchmark execution with warmup and measured iterations.
- [x] Failure-aware benchmark execution.
- [x] Statistical performance and reliability analysis.
- [x] Environment metadata collection.
- [x] Structured JSON result persistence.

### Phase 2 — Hardware Benchmarking and Reliability

- [x] GPU VRAM and utilization monitoring.
- [x] System RAM monitoring.
- [x] Periodic resource sampling and per-iteration statistics.
- [x] Initial and final resource snapshots.
- [x] Pre-warmup and post-warmup profiling.
- [x] Failure recovery and consecutive-failure analysis.
- [x] YAML-driven experiment execution.
- [x] Sustained inference stress testing.
- [x] End-to-end experiment execution and result persistence.

Hardware monitoring and profiling are considered complete for the current feature scope. Hardware capacity profiling and additional workload scenarios are deferred.

### Phase 3 — Model Quality Evaluation

- [x] Dataset-driven task evaluation.
- [x] Dataset loading and validation.
- [x] Isolated execution and testing of generated code.
- [x] Local and remote execution backend interfaces.
- [x] Task-level and dataset-level correctness metrics.
- [x] Deterministic evaluation.
- [x] Rubric-based LLM-as-a-judge evaluation.
- [x] Hybrid evaluation combining execution evidence and judge scoring.
- [x] Deterministic evidence-based score constraints.
- [x] Multi-model comparison runner.
- [x] Structured comparison result persistence.
- [ ] Broader code-generation datasets and difficulty levels.
- [ ] Code understanding evaluation.
- [ ] Structured extraction evaluation.
- [ ] Additional task-specific quality metrics.
- [ ] Judge calibration and reliability improvements.

### Phase 4 — Retrieval-Augmented Generation

**Core pipeline**

- [x] RAG configuration models.
- [x] Document, query, dataset, and chunk models.
- [x] JSONL document and query loading with validation.
- [x] Fixed-size character-based chunking with configurable overlap.
- [x] Embedding provider abstraction.
- [x] Ollama embedding provider and batch embedding support.
- [x] Local embedding smoke test using `nomic-embed-text`.
- [x] Framework-independent vector store interface.
- [x] Qdrant vector storage and local persistence.
- [x] Similarity search and collection management.
- [x] Multi-format document ingestion.
- [x] Reusable indexing pipeline.
- [x] Retrieval pipeline and source metadata preservation.
- [x] Retrieval evaluation metrics.
- [x] Native Python RAG generation.
- [x] Ollama generation provider.
- [x] Integration with the generic experiment architecture.
- [x] YAML-driven RAG experiment configuration.
- [x] Structured RAG result persistence.

**Future RAG improvements**

- [ ] Reuse persistent indexes across experiment runs.
- [ ] Advanced metadata filtering.
- [ ] Hybrid search.
- [ ] Reranking strategies.
- [ ] Answer-quality evaluation, including relevance and faithfulness.
- [ ] Local LLM-as-a-judge evaluation for RAG answers.
- [ ] Streaming generation.
- [ ] Additional embedding and generation providers.
- [ ] Additional vector store implementations.
- [ ] LangChain RAG implementation.
- [ ] LangGraph RAG implementation.
- [ ] Larger and more diverse RAG evaluation datasets.

The initial RAG implementation prioritizes a complete native pipeline before introducing additional frameworks or advanced retrieval strategies.

### Future Work

- [ ] Additional inference runtime integrations.
  - [ ] llama.cpp
  - [ ] LM Studio
  - [ ] Hugging Face Transformers
  - [ ] Additional local inference engines
- [ ] Standardized evaluation framework integrations.
  - [ ] LM Evaluation Harness
- [ ] Agent workflow evaluation.
- [ ] Safety and robustness evaluation.
- [ ] Fine-tuning and model optimization experiments.
- [ ] Hardware capacity profiling.
- [ ] Application-driven model recommendations.
- [ ] Read-only benchmark and evaluation comparison dashboard.

## Future Direction

The long-term goal is to evolve this project from a local benchmarking tool into an application-driven model evaluation platform.

Given a particular workload, hardware environment, and operational constraints, the evaluator should help identify suitable models and configurations while making the underlying performance, quality, resource consumption, and reliability tradeoffs transparent.

Rather than optimizing for a single benchmark score, the project aims to answer a more practical question:

**Which model is the best fit for this application, and what tradeoffs come with that choice?**
