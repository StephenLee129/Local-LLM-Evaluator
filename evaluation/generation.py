from evaluation.models import EvaluationTask
from runtimes.base import (
    GenerationRequest,
    GenerationResult,
    InferenceRuntime,
)


class GenerationService:
    """Build prompts and generate model responses for evaluation tasks."""

    def __init__(self, runtime: InferenceRuntime):
        self.runtime = runtime

    def generate(
        self,
        task: EvaluationTask,
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> GenerationResult:
        """Generate a response using a prompt built for the task strategy."""

        request = GenerationRequest(
            model=model,
            prompt=self.build_prompt(task),
            temperature=temperature,
            max_tokens=max_tokens,
        )

        return self.runtime.generate(request)

    @staticmethod
    def build_prompt(task: EvaluationTask) -> str:
        """Build a generation prompt appropriate for the evaluation strategy."""

        if task.evaluation_strategy == "llm_judge":
            return f"""You are an assistant completing the requested task.

Task: {task.description}

Instructions:
{task.instructions}

Provide a complete, clear response that addresses the task.
"""

        implementation_type = (
            "class"
            if task.test_protocol == "class_operations"
            else "function"
        )

        if task.evaluation_strategy == "hybrid":
            return f"""You are an experienced Python programmer.

Complete the requested task with a working Python implementation and a
clear explanation.

Task: {task.description}

Instructions:
{task.instructions}

Requirements:
- Implement the {implementation_type} named `{task.entry_point}`.
- Include exactly one Python code block, marked with ```python.
- Start the code block with the exact marker: ```python
- End the code block with the exact marker: ```
- Never omit the closing code fence.
- Put the complete, executable implementation inside the code block.
- Do not put implementation code outside the code block.
- The Python code block must contain ONLY executable implementation code.
- Do not put explanations, prose, or explanatory comments inside the code block.
- Immediately after the closing code fence, write a separate section titled "Explanation".
- In that section, explain the data structures and important implementation decisions.
- Include the expected time complexity of the required operations.
- Do not include test cases or expected outputs.
- Follow all specified edge cases and tie-breaking rules exactly.
"""

        return f"""You are an experienced Python programmer.

Implement the requested {implementation_type}.

Task: {task.description}

Instructions:
{task.instructions}

Requirements:
- Implement the {implementation_type} named `{task.entry_point}`.
- Return only executable Python code.
- Do not include Markdown code fences.
- Do not include explanations or test cases.
"""
