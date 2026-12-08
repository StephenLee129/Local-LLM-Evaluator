import argparse
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

try:
    import psutil
except ImportError:
    psutil = None

try:
    import pynvml
except ImportError:
    pynvml = None


DEFAULT_BASE_URL = "http://127.0.0.1:8888/v1"
DEFAULT_PROMPT = (
    "Explain what a Python dictionary is, how it works, "
    "and provide a short practical example."
)
DEFAULT_MONITOR_INTERVAL = 0.5
DEFAULT_MIN_FREE_RAM_GB = 2.0
BYTES_PER_GB = 1024 ** 3


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark a model through the Unsloth OpenAI-compatible API."
    )

    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL),
    )
    parser.add_argument("--max-tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--prompt-file", type=Path)

    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable or disable model thinking. Defaults to disabled.",
    )

    parser.add_argument(
        "--monitor-interval",
        type=float,
        default=DEFAULT_MONITOR_INTERVAL,
        help="Resource monitoring interval in seconds.",
    )

    parser.add_argument(
        "--min-free-ram-gb",
        type=float,
        default=DEFAULT_MIN_FREE_RAM_GB,
        help="Warn when available system RAM drops below this threshold.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark_results"),
    )

    return parser.parse_args()


def get_model_metadata(base_url, headers, model_name):
    try:
        response = requests.get(
            f"{base_url.rstrip('/')}/models",
            headers=headers,
            timeout=10,
        )
        response.raise_for_status()

        models = response.json().get("data", [])

        for model in models:
            if model.get("id") == model_name:
                return model

    except (requests.RequestException, ValueError) as exc:
        print(f"Warning: Could not retrieve model metadata: {exc}")

    return None


def bytes_to_gb(value):
    if value is None:
        return None

    return round(value / BYTES_PER_GB, 3)


def get_resource_snapshot(gpu_handles, process):
    snapshot = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "system_ram": None,
        "process_memory": None,
        "gpus": [],
    }

    if psutil is not None:
        try:
            memory = psutil.virtual_memory()

            snapshot["system_ram"] = {
                "total_gb": bytes_to_gb(memory.total),
                "available_gb": bytes_to_gb(memory.available),
                "used_gb": bytes_to_gb(memory.used),
                "percent_used": memory.percent,
            }

            if process is not None:
                snapshot["process_memory"] = {
                    "rss_gb": bytes_to_gb(
                        process.memory_info().rss
                    ),
                }

        except (psutil.Error, OSError):
            pass

    if gpu_handles and pynvml is not None:
        for index, handle in enumerate(gpu_handles):
            try:
                memory = pynvml.nvmlDeviceGetMemoryInfo(handle)

                gpu = {
                    "index": index,
                    "name": pynvml.nvmlDeviceGetName(handle),
                    "memory_total_gb": bytes_to_gb(memory.total),
                    "memory_used_gb": bytes_to_gb(memory.used),
                    "memory_free_gb": bytes_to_gb(memory.free),
                    "utilization_percent": None,
                }

                try:
                    utilization = (
                        pynvml.nvmlDeviceGetUtilizationRates(handle)
                    )
                    gpu["utilization_percent"] = utilization.gpu
                except pynvml.NVMLError:
                    pass

                snapshot["gpus"].append(gpu)

            except pynvml.NVMLError:
                continue

    return snapshot


class ResourceMonitor:
    def __init__(self, interval_seconds):
        self.interval_seconds = interval_seconds
        self.stop_event = threading.Event()
        self.thread = None

        self.gpu_handles = []
        self.nvml_initialized = False
        self.started = False
        self.stopped = False

        self.process = (
            psutil.Process(os.getpid())
            if psutil is not None
            else None
        )

        self.snapshots = []
        self.monitor_errors = []

        if psutil is None:
            self.monitor_errors.append(
                "psutil is not installed; system RAM monitoring unavailable."
            )

        if pynvml is not None:
            try:
                pynvml.nvmlInit()
                self.nvml_initialized = True

                device_count = pynvml.nvmlDeviceGetCount()

                for index in range(device_count):
                    self.gpu_handles.append(
                        pynvml.nvmlDeviceGetHandleByIndex(index)
                    )

            except pynvml.NVMLError as exc:
                self.monitor_errors.append(
                    f"GPU monitoring unavailable: {exc}"
                )
                self.cleanup()
        else:
            self.monitor_errors.append(
                "pynvml is not installed; GPU monitoring unavailable."
            )

        self.take_snapshot()

    def take_snapshot(self):
        snapshot = get_resource_snapshot(
            self.gpu_handles,
            self.process,
        )

        self.snapshots.append(snapshot)

    def _monitor_loop(self):
        while not self.stop_event.wait(self.interval_seconds):
            try:
                self.take_snapshot()
            except Exception as exc:
                self.monitor_errors.append(
                    f"Resource sampling error: {exc}"
                )

    def start(self):
        if self.started:
            return

        self.thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True,
        )
        self.thread.start()
        self.started = True

    def stop(self):
        if self.stopped:
            return

        self.stop_event.set()

        if self.thread is not None:
            self.thread.join()

        try:
            self.take_snapshot()
        except Exception as exc:
            self.monitor_errors.append(
                f"Final resource sampling error: {exc}"
            )

        self.stopped = True

    def get_summary(self):
        ram_snapshots = [
            snapshot["system_ram"]
            for snapshot in self.snapshots
            if snapshot["system_ram"] is not None
        ]

        process_snapshots = [
            snapshot["process_memory"]
            for snapshot in self.snapshots
            if snapshot["process_memory"] is not None
        ]

        gpu_samples_by_index = {}

        for snapshot in self.snapshots:
            for gpu in snapshot["gpus"]:
                gpu_samples_by_index.setdefault(
                    gpu["index"], []
                ).append(gpu)

        gpu_summaries = []

        for index, gpu_samples in sorted(
            gpu_samples_by_index.items()
        ):
            gpu_summaries.append({
                "index": index,
                "name": gpu_samples[0]["name"],
                "memory_total_gb": gpu_samples[0]["memory_total_gb"],
                "peak_memory_used_gb": max(
                    sample["memory_used_gb"]
                    for sample in gpu_samples
                ),
                "minimum_memory_free_gb": min(
                    sample["memory_free_gb"]
                    for sample in gpu_samples
                ),
                "peak_utilization_percent": max(
                    (
                        sample["utilization_percent"]
                        for sample in gpu_samples
                        if sample["utilization_percent"] is not None
                    ),
                    default=None,
                ),
            })

        ram_summary = None

        if ram_snapshots:
            ram_summary = {
                "total_gb": ram_snapshots[0]["total_gb"],
                "available_before_gb": ram_snapshots[0]["available_gb"],
                "available_after_gb": ram_snapshots[-1]["available_gb"],
                "minimum_available_gb": min(
                    sample["available_gb"]
                    for sample in ram_snapshots
                ),
                "peak_used_gb": max(
                    sample["used_gb"]
                    for sample in ram_snapshots
                ),
                "peak_percent_used": max(
                    sample["percent_used"]
                    for sample in ram_snapshots
                ),
            }

        process_summary = None

        if process_snapshots:
            process_summary = {
                "rss_before_gb": process_snapshots[0]["rss_gb"],
                "rss_after_gb": process_snapshots[-1]["rss_gb"],
                "peak_rss_gb": max(
                    sample["rss_gb"]
                    for sample in process_snapshots
                ),
            }

        return {
            "sampling_interval_seconds": self.interval_seconds,
            "sample_count": len(self.snapshots),
            "system_ram": ram_summary,
            "benchmark_process_memory": process_summary,
            "gpus": gpu_summaries,
            "monitor_errors": self.monitor_errors,
        }

    def cleanup(self):
        if self.nvml_initialized:
            try:
                pynvml.nvmlShutdown()
            except pynvml.NVMLError:
                pass
            finally:
                self.nvml_initialized = False


def run_benchmark(args):
    if args.max_tokens <= 0:
        raise ValueError("--max-tokens must be greater than zero.")

    if args.monitor_interval <= 0:
        raise ValueError("--monitor-interval must be greater than zero.")

    if args.min_free_ram_gb < 0:
        raise ValueError("--min-free-ram-gb cannot be negative.")

    api_key = os.getenv("UNSLOTH_API_KEY")

    if not api_key:
        raise RuntimeError(
            "UNSLOTH_API_KEY is not set in this shell session."
        )

    prompt = args.prompt

    if args.prompt_file:
        prompt = args.prompt_file.read_text(encoding="utf-8")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    base_url = args.base_url.rstrip("/")
    model_metadata = get_model_metadata(
        base_url, headers, args.model
    )

    payload = {
        "model": args.model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_thinking": args.thinking,
    }

    output_parts = []
    reasoning_parts = []

    prompt_tokens = None
    completion_tokens = None
    reasoning_tokens = None
    first_event_time = None
    first_content_time = None

    monitor = ResourceMonitor(args.monitor_interval)

    print(f"\nModel: {args.model}")
    print(f"Thinking: {args.thinking}")
    print(f"Maximum tokens: {args.max_tokens}")

    initial_ram = (
        monitor.snapshots[0]["system_ram"]
        if monitor.snapshots
        else None
    )

    if initial_ram:
        print(
            "Available RAM before benchmark: "
            f"{initial_ram['available_gb']:.2f} GB"
        )

        if initial_ram["available_gb"] < args.min_free_ram_gb:
            print(
                "WARNING: Available RAM is already below "
                f"{args.min_free_ram_gb:.2f} GB."
            )

    if monitor.monitor_errors:
        for error in monitor.monitor_errors:
            print(f"Monitoring warning: {error}")

    print("\nGenerating response...\n")

    start_time = time.perf_counter()
    stream_completed = False
    monitor.start()

    try:
        with requests.post(
            f"{base_url}/chat/completions",
            json=payload,
            headers=headers,
            stream=True,
            timeout=(10, 600),
        ) as response:
            response.raise_for_status()

            for line in response.iter_lines(
                chunk_size=1,
                decode_unicode=False,
            ):
                if not line:
                    continue

                if isinstance(line, bytes):
                    line = line.decode("utf-8")

                if not line.startswith("data:"):
                    continue

                data = line[len("data:"):].strip()

                if data == "[DONE]":
                    stream_completed = True
                    break

                chunk = json.loads(data)

                if "error" in chunk:
                    raise RuntimeError(str(chunk["error"]))

                usage = chunk.get("usage")

                if usage:
                    prompt_tokens = usage.get("prompt_tokens")
                    completion_tokens = usage.get(
                        "completion_tokens"
                    )

                    details = usage.get(
                        "completion_tokens_details", {}
                    )
                    reasoning_tokens = details.get(
                        "reasoning_tokens"
                    )

                choices = chunk.get("choices", [])

                if not choices:
                    continue

                delta = choices[0].get("delta", {})

                reasoning = delta.get("reasoning_content")
                content = delta.get("content")

                if isinstance(reasoning, str) and reasoning:
                    now = time.perf_counter()

                    if first_event_time is None:
                        first_event_time = now

                    reasoning_parts.append(reasoning)

                if isinstance(content, str) and content:
                    now = time.perf_counter()

                    if first_event_time is None:
                        first_event_time = now

                    if first_content_time is None:
                        first_content_time = now

                    output_parts.append(content)
                    print(content, end="", flush=True)

        if not stream_completed:
            raise RuntimeError(
                "Streaming response ended without a [DONE] marker. "
                "The benchmark result will not be saved."
            )

    except requests.RequestException as exc:
        raise RuntimeError(f"API request failed: {exc}") from exc

    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RuntimeError(
            f"Could not decode the streaming response: {exc}"
        ) from exc

    finally:
        try:
            monitor.stop()
        finally:
            monitor.cleanup()

    end_time = time.perf_counter()

    total_duration = end_time - start_time
    output = "".join(output_parts)
    reasoning_output = "".join(reasoning_parts)

    generation_duration = (
        end_time - first_event_time
        if first_event_time is not None
        else None
    )

    tokens_per_second = (
        completion_tokens / generation_duration
        if completion_tokens is not None
        and generation_duration
        and generation_duration > 0
        else None
    )

    resource_summary = monitor.get_summary()
    ram_summary = resource_summary["system_ram"]

    if ram_summary:
        minimum_ram = ram_summary["minimum_available_gb"]

        if minimum_ram < args.min_free_ram_gb:
            print(
                "\nWARNING: Available system RAM dropped below "
                f"{args.min_free_ram_gb:.2f} GB during generation."
            )

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "model_metadata": model_metadata,
        "configuration": {
            "base_url": base_url,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "thinking": args.thinking,
            "monitor_interval_seconds": args.monitor_interval,
            "min_free_ram_warning_gb": args.min_free_ram_gb,
        },
        "metrics": {
            "total_duration_seconds": round(total_duration, 3),
            "time_to_first_event_seconds": (
                round(first_event_time - start_time, 3)
                if first_event_time is not None else None
            ),
            "time_to_first_content_token_seconds": (
                round(first_content_time - start_time, 3)
                if first_content_time is not None else None
            ),
            "generation_duration_seconds": (
                round(generation_duration, 3)
                if generation_duration is not None else None
            ),
            "tokens_per_second": (
                round(tokens_per_second, 2)
                if tokens_per_second is not None else None
            ),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "output_characters": len(output),
            "reasoning_characters": len(reasoning_output),
        },
        "resources": resource_summary,
        "prompt": prompt,
        "output": output,
        "reasoning_output": reasoning_output,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_model_name = args.model.replace("/", "_").replace(":", "_")
    output_path = (
        args.output_dir /
        f"{timestamp}_{safe_model_name}.json"
    )

    output_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print("\n\n--- Benchmark Results ---")
    print(f"Total duration: {total_duration:.2f}s")

    if result["metrics"]["time_to_first_content_token_seconds"] is not None:
        print(
            "Time to first content token: "
            f"{result['metrics']['time_to_first_content_token_seconds']:.2f}s"
        )

    if tokens_per_second is not None:
        print(f"Throughput: {tokens_per_second:.2f} tokens/sec")

    print(f"Prompt tokens: {prompt_tokens}")
    print(f"Completion tokens: {completion_tokens}")
    print(f"Reasoning tokens: {reasoning_tokens}")
    print(f"Output characters: {len(output)}")

    print("\n--- Resource Usage ---")

    if ram_summary:
        print(
            "Available RAM before: "
            f"{ram_summary['available_before_gb']:.2f} GB"
        )
        print(
            "Available RAM after: "
            f"{ram_summary['available_after_gb']:.2f} GB"
        )
        print(
            "Minimum available RAM: "
            f"{ram_summary['minimum_available_gb']:.2f} GB"
        )
        print(
            "Peak system RAM used: "
            f"{ram_summary['peak_used_gb']:.2f} GB"
        )

    process_summary = resource_summary["benchmark_process_memory"]

    if process_summary:
        print(
            "Benchmark process peak RAM: "
            f"{process_summary['peak_rss_gb']:.2f} GB"
        )

    for gpu in resource_summary["gpus"]:
        print(f"\nGPU {gpu['index']}: {gpu['name']}")
        print(
            "Peak dedicated VRAM: "
            f"{gpu['peak_memory_used_gb']:.2f} GB"
        )
        print(
            "Minimum free VRAM: "
            f"{gpu['minimum_memory_free_gb']:.2f} GB"
        )

        if gpu["peak_utilization_percent"] is not None:
            print(
                "Peak GPU utilization: "
                f"{gpu['peak_utilization_percent']}%"
            )

    print(
        f"\nResource samples collected: "
        f"{resource_summary['sample_count']}"
    )

    print(f"\nResults saved to: {output_path.resolve()}")


if __name__ == "__main__":
    try:
        run_benchmark(parse_args())
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"\nBenchmark failed: {exc}")
