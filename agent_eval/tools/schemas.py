"""OpenAI/DeepSeek-compatible JSON schemas for every tool."""

from __future__ import annotations

RUN_PYTHON_SCHEMA = {
    "type": "function",
    "function": {
        "name": "run_python",
        "description": (
            "Execute a Python 3 snippet in an isolated temporary directory and return "
            "stdout, stderr and the exit code. Use it to test your implementation on "
            "examples or edge cases before submitting. There is no network access and "
            "the working directory is empty except for your code. Each call starts fresh."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Complete, self-contained Python source to execute.",
                },
                "timeout_s": {
                    "type": "number",
                    "description": "Optional wall-clock limit in seconds (default 5, max 10).",
                },
            },
            "required": ["code"],
        },
    },
}

SEARCH_DOCS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_docs",
        "description": (
            "Search the local engineering handbook for algorithm patterns, Python "
            "idioms and known pitfalls. Returns the most relevant sections with sources. "
            "Use it when you are unsure about an approach or need a reference implementation."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords, e.g. 'binary search boundary' or 'heap top k'.",
                },
                "k": {
                    "type": "integer",
                    "description": "Number of sections to return (1-5, default 3).",
                },
            },
            "required": ["query"],
        },
    },
}

SUBMIT_SOLUTION_SCHEMA = {
    "type": "function",
    "function": {
        "name": "submit_solution",
        "description": (
            "Submit the final answer. This ends the episode. The code must be complete, "
            "self-contained Python defining the required function, with no test harness, "
            "no input() calls and no file or network access. Call this exactly once when done."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "The complete final Python source file.",
                },
                "explanation": {
                    "type": "string",
                    "description": "Short explanation of the algorithm and complexity.",
                },
            },
            "required": ["code"],
        },
    },
}

SCHEMAS = {
    "run_python": RUN_PYTHON_SCHEMA,
    "search_docs": SEARCH_DOCS_SCHEMA,
    "submit_solution": SUBMIT_SOLUTION_SCHEMA,
}