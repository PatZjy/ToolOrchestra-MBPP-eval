# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MBPP evaluation using the ToolOrchestra framework.

Follows the same orchestration pattern as eval_hle.py:
  - Uses get_llm_response() from LLM_CALL.py for all LLM calls
  - Loads tool definitions from tools.json
  - Single-turn orchestration: each step builds fresh context from accumulated results
  - call_tool() dispatcher with the same interface as eval_hle.py

Supports two orchestrator modes:
  - Nemotron-Orchestrator-8B via vLLM (--model_config)
  - Gemini-2.5-flash as orchestrator fallback (default, no vLLM needed)
"""

import os
import sys
import time
import math
import json
import subprocess
import argparse
import tempfile
import asyncio
import logging
from datasets import load_dataset

logging.disable(logging.CRITICAL)

# Import ToolOrchestra's central LLM interface
sys.path.append(os.getenv("REPO_PATH", os.path.join(os.path.dirname(__file__), "..")))
from LLM_CALL import get_llm_response

# ---------------------------------------------------------------------------
# Global state (set in main, same pattern as eval_hle.py)
# ---------------------------------------------------------------------------
MODEL_NAME = None
MAX_ROUNDS = None
vllm_model_configs = None

# Load tool definitions from tools.json, filtered for MBPP-relevant tools
MBPP_TOOL_NAMES = {"call_gemini_flash", "call_gemini_pro", "python_interpreter"}

_tools_path = os.path.join(os.path.dirname(__file__), "tools.json")
with open(_tools_path) as f:
    _all_tools = json.load(f)
raw_tools = [t for t in _all_tools if t["function"]["name"] in MBPP_TOOL_NAMES]
# Gemini-only tools (for phase 1: code generation)
gemini_only_tools = [t for t in raw_tools if t["function"]["name"] != "python_interpreter"]

# Tool validation registry (same structure as eval_hle.py ALL_TOOLS)
ALL_TOOLS = {
    "call_gemini_flash": {"prompt": "any"},
    "call_gemini_pro": {"prompt": "any"},
    "python_interpreter": {"code": "any"},
}

# Pricing: dollars per 1M tokens
TOOL_PRICING = {
    "gemini-2.5-flash": {
        "input_tokens_per_million": 0.30 / 1_000_000,
        "output_tokens_per_million": 2.50 / 1_000_000,
    },
    "gemini-2.5-pro": {
        "input_tokens_per_million": 1.25 / 1_000_000,
        "output_tokens_per_million": 10.00 / 1_000_000,
    },
}


# ---------------------------------------------------------------------------
# Async executor (reused from eval_hle.py)
# ---------------------------------------------------------------------------
async def run_all(task_list, concurrency=2):
    """Run (func, arg) pairs concurrently via ThreadPoolExecutor."""
    from concurrent.futures import ThreadPoolExecutor

    loop = asyncio.get_running_loop()
    sem = asyncio.Semaphore(concurrency)

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        async def run_one(idx, func, arg):
            async with sem:
                res = await loop.run_in_executor(executor, func, arg)
                return idx, res

        task_list = list(task_list)
        tasks = [asyncio.create_task(run_one(i, f, a))
                 for i, (f, a) in enumerate(task_list)]
        results = [None] * len(tasks)
        for fut in asyncio.as_completed(tasks):
            idx, res = await fut
            results[idx] = res
        return results


# ---------------------------------------------------------------------------
# run_code: execute Python via tempfile (avoids python -c shell fragility)
# ---------------------------------------------------------------------------
def run_code(code, timeout=30):
    """Execute Python code by writing to a temp file and running it."""
    tmp_file = None
    try:
        tmp_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False
        )
        tmp_file.write(code)
        tmp_file.close()
        result = subprocess.run(
            [sys.executable, tmp_file.name],
            capture_output=True, text=True, timeout=timeout,
        )
        if result.returncode == 0:
            return True, result.stdout
        else:
            return False, result.stderr
    except subprocess.TimeoutExpired:
        return False, "Execution timed out"
    except Exception as e:
        return False, str(e)
    finally:
        if tmp_file and os.path.exists(tmp_file.name):
            os.unlink(tmp_file.name)


# ---------------------------------------------------------------------------
# call_tool: same dispatcher pattern as eval_hle.py
# ---------------------------------------------------------------------------
def call_tool(arguments):
    """Dispatch and execute a tool call.

    Same interface as eval_hle.py call_tool():
      - Takes a dict with 'tool' key plus tool-specific arguments
      - Returns the same dict with 'response' field added

    MBPP-specific: 'test_assertions' field is force-appended to
    python_interpreter code to prevent false positives.
    """
    if arguments["tool"] in ("call_gemini_flash", "call_gemini_pro"):
        model_name = ("gemini-2.5-flash" if arguments["tool"] == "call_gemini_flash"
                       else "gemini-2.5-pro")
        answer = ""
        while answer == "":
            try:
                raw = get_llm_response(
                    model_name,
                    [{"role": "user", "content": arguments["prompt"]}],
                    temperature=0.2,
                    return_raw_response=True,
                )
                answer = (raw.text or "") if hasattr(raw, "text") else str(raw)
                # Extract token usage for cost calculation
                if hasattr(raw, "usage_metadata") and raw.usage_metadata:
                    um = raw.usage_metadata
                    pricing = TOOL_PRICING.get(model_name, {})
                    cost = (
                        (getattr(um, "prompt_token_count", 0) or 0) * pricing.get("input_tokens_per_million", 0)
                        + (getattr(um, "candidates_token_count", 0) or 0) * pricing.get("output_tokens_per_million", 0)
                    )
                    arguments["cost"] = cost
                else:
                    arguments["cost"] = 0.0
            except Exception as e:
                print(f"[ERROR] {arguments['tool']} failed: {e}")
                time.sleep(10)
        arguments["response"] = answer
        return arguments

    elif arguments["tool"] == "python_interpreter":
        code = arguments.get("code", "")
        # Force-append ground-truth test assertions to prevent false positives
        test_assertions = arguments.get("test_assertions", "")
        if test_assertions:
            code = code.rstrip() + "\n\n# --- Ground-truth test cases ---\n" + test_assertions
        success, output = run_code(code)
        if success:
            arguments["response"] = (
                f"Execution succeeded:\n{output}" if output
                else "Execution succeeded (no output)."
            )
        else:
            arguments["response"] = f"Execution failed:\n{output}"
        return arguments

    else:
        arguments["response"] = f"Unknown tool: {arguments['tool']}"
        return arguments


# ---------------------------------------------------------------------------
# extract_tool_calls: normalize responses from OpenAI/vLLM and Gemini formats
# ---------------------------------------------------------------------------
def extract_tool_calls(response, is_gemini=False):
    """Extract tool calls from orchestrator response.

    Returns list of dicts: [{"name": str, "arguments": dict}, ...]
    Works for both OpenAI/vLLM responses and Gemini raw responses.
    """
    if is_gemini:
        try:
            parts = response.candidates[0].content.parts
            calls = []
            for p in parts:
                if p.function_call:
                    fc = p.function_call
                    calls.append({
                        "name": fc.name,
                        "arguments": dict(fc.args) if fc.args else {},
                    })
            return calls
        except Exception:
            return []
    else:
        # OpenAI / vLLM format
        try:
            tool_calls = response.choices[0].message.tool_calls
            if not tool_calls:
                return []
            calls = []
            for tc in tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except (json.JSONDecodeError, TypeError):
                    args = {}
                calls.append({
                    "name": tc.function.name,
                    "arguments": args,
                })
            return calls
        except Exception:
            return []


# ---------------------------------------------------------------------------
# run_single: orchestration loop (follows eval_hle.py run_single pattern)
# ---------------------------------------------------------------------------
def _extract_code_from_response(text):
    """Extract Python code from a Gemini response (fenced or raw)."""
    import re
    # Try fenced code blocks first
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if blocks:
        return "\n\n".join(blocks)
    # Fallback: return the whole text (might be raw code)
    return text.strip()


def run_single(e):
    """Solve a single MBPP task using a two-phase orchestration loop.

    Phase 1: Orchestrator selects a Gemini tool (only Gemini tools offered)
             to generate code for the problem.
    Phase 2: Extract code from Gemini response, run in python_interpreter
             with ground-truth test assertions appended.
    If tests fail, loop back to Phase 1 with error context.
    """
    task_id = e["task_id"]
    task_desc = e["prompt"]
    test_cases = e["test_list"]
    test_imports = e.get("test_imports", [])

    test_code_str = "\n".join(test_cases)
    imports_str = "\n".join(test_imports).strip()
    setup = imports_str + "\n" if imports_str else ""
    test_assertions = setup + test_code_str

    # Extract expected function name from test assertions
    import re
    _fn_match = re.search(r"assert\s+(\w+)\s*\(", test_code_str)
    entry_point = _fn_match.group(1) if _fn_match else None

    # Context accumulators
    code_list = []
    tool_trace = []
    total_cost = 0.0
    passed = False
    is_gemini_orchestrator = vllm_model_configs is None

    for step in range(MAX_ROUNDS):
        # Build context string from accumulated code/execution results
        code_str = ""
        for _, code_piece in enumerate(code_list):
            code_str += (
                f"```python\n{code_piece['code']}\n```\n\n"
                f"```output\n{code_piece['output']}\n```\n\n"
            )

        # Build prompt
        problem_prompt = f"Problem: {task_desc}\n\n"
        if entry_point:
            problem_prompt += f"The function MUST be named exactly `{entry_point}`.\n\n"
        problem_prompt += f"Test cases that must pass:\n{test_code_str}\n"
        if setup.strip():
            problem_prompt += f"\nTest setup code:\n{setup}\n"
        if code_str:
            problem_prompt += f"\nPrevious code and execution outputs:\n{code_str}"
        problem_prompt += "\nUse a tool to generate code for this problem."

        chat = [
            {"role": "system", "content": "You are good at using tools."},
            {"role": "user", "content": problem_prompt},
        ]

        # --- Phase 1: Ask orchestrator to pick a Gemini tool (only Gemini tools offered) ---
        try:
            if is_gemini_orchestrator:
                response = get_llm_response(
                    model="gemini-2.5-flash",
                    messages=chat,
                    tools=gemini_only_tools,
                    return_raw_response=True,
                    temperature=0.2,
                )
            else:
                response = get_llm_response(
                    model=MODEL_NAME,
                    messages=chat,
                    tools=gemini_only_tools,
                    return_raw_response=True,
                    model_type="vllm",
                    model_config=vllm_model_configs[MODEL_NAME],
                    temperature=1,
                    max_length=5000,
                    model_config_path=vllm_model_configs.get("vllm_model_config_path"),
                    model_config_idx=e.get("eid", 0),
                )
        except Exception as exc:
            print(f"    Orchestrator call failed at step {step + 1}: {exc}")
            time.sleep(5)
            continue

        if isinstance(response, str):
            print(f"    [DEBUG] Orchestrator returned string: {response[:200]}")
            continue

        # Debug: show raw response
        if not is_gemini_orchestrator:
            try:
                msg = response.choices[0].message
                print(f"    [DEBUG] content={msg.content[:200] if msg.content else None}, "
                      f"tool_calls={msg.tool_calls}")
            except Exception:
                pass

        # Extract tool call — must be a Gemini tool
        tool_calls = extract_tool_calls(response, is_gemini=is_gemini_orchestrator)
        if not tool_calls:
            print(f"    [DEBUG] No tool calls extracted, breaking")
            break

        # Find first valid Gemini tool call
        gemini_call = None
        for tc in tool_calls:
            if tc["name"] in ("call_gemini_flash", "call_gemini_pro") and "prompt" in tc["arguments"]:
                gemini_call = tc
                break
        if not gemini_call:
            continue

        # Execute Gemini tool
        gemini_arg = {
            "tool": gemini_call["name"],
            "prompt": gemini_call["arguments"]["prompt"],
            "id": task_id,
        }
        gemini_result = call_tool(gemini_arg)
        gemini_response = gemini_result.get("response", "") or ""
        total_cost += gemini_result.get("cost", 0.0)

        tool_trace.append({
            "step": step + 1,
            "phase": "gemini",
            "tool": gemini_call["name"],
            "result_preview": gemini_response[:500],
        })

        if not gemini_response.strip():
            continue

        # --- Phase 2: Extract code and run in python_interpreter ---
        code = _extract_code_from_response(gemini_response)
        exec_arg = {
            "tool": "python_interpreter",
            "code": code,
            "test_assertions": test_assertions,
            "id": task_id,
        }
        exec_result = call_tool(exec_arg)
        exec_response = exec_result.get("response", "")

        tool_trace.append({
            "step": step + 1,
            "phase": "execute",
            "tool": "python_interpreter",
            "result_preview": exec_response[:500],
            "passed": exec_response.startswith("Execution succeeded"),
        })

        code_list.append({
            "code": code,
            "output": exec_response,
        })

        if exec_response.startswith("Execution succeeded"):
            passed = True
            break

    return {
        "task_id": task_id,
        "description": task_desc,
        "passed": passed,
        "cost": total_cost,
        "tool_trace": tool_trace,
    }


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------
def wilson_ci(successes, total, z=1.96):
    """Wilson score 95% confidence interval."""
    if total == 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    denom = 1 + z ** 2 / total
    center = (p + z ** 2 / (2 * total)) / denom
    margin = (
        z * math.sqrt((p * (1 - p) + z ** 2 / (4 * total)) / total) / denom
    )
    return p, max(0.0, center - margin), min(1.0, center + margin)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    global MODEL_NAME, MAX_ROUNDS, vllm_model_configs

    parser = argparse.ArgumentParser(
        description="Run MBPP evaluation with ToolOrchestra"
    )
    parser.add_argument(
        "--model_name", type=str, default=None,
        help="Orchestrator model name (e.g. path to Nemotron-Orchestrator-8B on vLLM server)",
    )
    parser.add_argument(
        "--model_config", type=str, default=None,
        help=(
            "Path to model_config JSON (vLLM server endpoints, same format as eval_hle.py). "
            "If not set, uses gemini-2.5-flash as orchestrator."
        ),
    )
    parser.add_argument(
        "--orchestrator_url", type=str, default=None,
        help=(
            "Direct vLLM server URL (e.g. https://xxxx.ngrok.io/v1). "
            "Shorthand for Colab/ngrok setups — auto-generates model_config. "
            "Overrides --model_config if both are set."
        ),
    )
    parser.add_argument(
        "--num_tasks", type=int, default=0,
        help="Number of tasks to evaluate (0 = all, default: 0)",
    )
    parser.add_argument(
        "--output_dir", type=str, default="outputs/mbpp",
        help="Directory to save results (default: outputs/mbpp)",
    )
    parser.add_argument(
        "--max_rounds", type=int, default=2,
        help="Max orchestrator rounds per task (default: 2)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from existing results file, skipping already-completed tasks",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    MAX_ROUNDS = args.max_rounds

    # Set up orchestrator model config
    if args.orchestrator_url:
        # Shorthand for Colab/ngrok: auto-generate model_config from URL
        model_name = args.model_name or "./Nemotron-Orchestrator-8B"
        url = args.orchestrator_url.rstrip("/")
        if not url.endswith("/v1"):
            url += "/v1"
        vllm_model_configs = {
            model_name: [{"base_url": url}],
            "vllm_model_config_path": None,
        }
        MODEL_NAME = model_name
        print(f"Orchestrator: {MODEL_NAME} (vLLM via URL)")
        print(f"URL: {url}")
    elif args.model_config and args.model_name:
        # Standard eval_hle.py pattern: load model_config JSON with ip_addr:port
        with open(args.model_config) as f:
            vllm_model_configs = json.load(f)
        MODEL_NAME = args.model_name
        print(f"Orchestrator: {MODEL_NAME} (vLLM)")
        print(f"Model config: {args.model_config}")
    else:
        # Fallback: use Gemini as orchestrator (no vLLM needed)
        vllm_model_configs = None
        MODEL_NAME = "gemini-2.5-flash"
        print("Orchestrator: gemini-2.5-flash (no --model_config set)")

    # Load sanitized MBPP test split
    print("\nLoading sanitized MBPP dataset...")
    mbpp = load_dataset(
        "google-research-datasets/mbpp", "sanitized", split="test"
    )
    if args.num_tasks > 0:
        mbpp = mbpp.select(range(min(args.num_tasks, len(mbpp))))
    print(f"Evaluating {len(mbpp)} tasks\n")

    # Build examples list (same structure as eval_hle.py)
    examples = []
    for eid, item in enumerate(mbpp):
        e = dict(item)
        e["eid"] = eid
        examples.append(e)

    # Resume: load existing results if --resume flag is set
    out_path = os.path.join(args.output_dir, "mbpp_results.json")
    completed_task_ids = set()
    all_results = []
    total_time = 0.0
    total_correct = 0
    total_cost = 0.0

    if args.resume and os.path.exists(out_path):
        with open(out_path) as f:
            prev = json.load(f)
        for r in prev.get("results", []):
            completed_task_ids.add(r["task_id"])
            all_results.append(r)
            total_time += r.get("time_s", 0)
            total_cost += r.get("cost", 0.0)
            if r["passed"]:
                total_correct += 1
        print(f"Resumed: {len(completed_task_ids)} tasks already completed, skipping them\n")

    # Helper to save results incrementally
    def _save_results():
        total_evaluated = len(all_results)
        if total_evaluated == 0:
            return
        accuracy_val, ci_low_val, ci_high_val = wilson_ci(total_correct, total_evaluated)
        avg_time_val = total_time / total_evaluated
        avg_cost_val = total_cost / total_evaluated
        summary = {
            "orchestrator": MODEL_NAME,
            "num_tasks": total_evaluated,
            "accuracy": round(accuracy_val, 6),
            "wilson_95_ci": [round(ci_low_val, 6), round(ci_high_val, 6)],
            "avg_time_s": round(avg_time_val, 3),
            "avg_cost": round(avg_cost_val, 8),
            "total_cost": round(total_cost, 8),
            "results": all_results,
        }
        with open(out_path, "w") as fout:
            json.dump(summary, fout, indent=2)

    # Run evaluation
    for idx, e in enumerate(examples):
        if e["task_id"] in completed_task_ids:
            print(f"[{idx + 1}/{len(examples)}] Task {e['task_id']}: SKIPPED (already completed)")
            continue

        print(f"[{idx + 1}/{len(examples)}] Task {e['task_id']}: {e['prompt'][:70]}...")

        start = time.time()
        result = run_single(e)
        elapsed = time.time() - start

        total_time += elapsed
        total_cost += result.get("cost", 0.0)
        if result["passed"]:
            total_correct += 1

        tools_used = [t["tool"] for t in result["tool_trace"]]
        status = "PASS" if result["passed"] else "FAIL"
        print(
            f"    [{status}] Time: {elapsed:.2f}s | "
            f"Steps: {len(result['tool_trace'])} | "
            f"Tools: {tools_used}"
        )

        result["time_s"] = round(elapsed, 3)
        all_results.append(result)

        # Save after every task so progress is never lost
        _save_results()

    # Final save & statistics
    _save_results()

    total_evaluated = len(all_results)
    accuracy, ci_low, ci_high = wilson_ci(total_correct, total_evaluated)
    avg_time = total_time / total_evaluated if total_evaluated else 0
    avg_cost = total_cost / total_evaluated if total_evaluated else 0

    print("\n" + "=" * 55)
    print(f"  Orchestrator: {MODEL_NAME}")
    print(f"  Evaluation complete: {total_evaluated} tasks")
    print(f"  Accuracy:      {total_correct}/{total_evaluated} = {accuracy:.4f}")
    print(f"  Wilson 95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
    print(f"  Average Time:  {avg_time:.2f} s/task")
    print(f"  Average Cost:  ${avg_cost:.6f} /task")
    print(f"  Total Cost:    ${total_cost:.6f}")
    print("=" * 55)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
