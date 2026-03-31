# Copyright 2025 The verl Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reward function for Lean theorem proving, registered under data_source 'lean_proving'."""

import logging
import os
import re
import shutil
import subprocess

logger = logging.getLogger(__name__)


def _discover_lean_path(lean_project_dir: str) -> str:
    """Discover LEAN_PATH from a lake project directory."""
    elan_lake = os.path.expanduser("~/.elan/bin/lake")
    lake_bin = elan_lake if os.path.exists(elan_lake) else shutil.which("lake")
    if not lake_bin:
        return ""
    try:
        result = subprocess.run(
            [lake_bin, "env", "bash", "-c", "echo $LEAN_PATH"],
            cwd=lean_project_dir,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return result.stdout.strip()
    except Exception:
        return ""


def extract_lean_code(solution_str: str) -> str:
    """Extract Lean code from a solution string.

    Supports:
    - ```lean ... ``` fenced code blocks
    - ```... ``` generic code blocks
    - Raw Lean code (fallback)
    """
    # Try lean-specific fenced block first
    match = re.search(r"```lean\s*\n(.*?)```", solution_str, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Try generic fenced block
    match = re.search(r"```\s*\n(.*?)```", solution_str, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Fallback: use the whole string
    return solution_str.strip()


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """Compute reward score for a Lean proving solution.

    Args:
        data_source: Should be "lean_proving".
        solution_str: The model's solution containing Lean code.
        ground_truth: Ground truth (unused for compilation-based checking, but may
            contain the expected theorem statement for reference).
        extra_info: Optional dict with keys:
            - lean_project_dir (str): Path to Lean project.
            - compile_timeout (float): Timeout for compilation.
            - check_axioms (bool): Whether to check axiom usage.

    Returns:
        dict with keys: score (float), valid (bool), compiler_output (str).
    """
    lean_code = extract_lean_code(solution_str)

    if not lean_code:
        return {"score": 0.0, "valid": False, "compiler_output": "No Lean code found in solution."}

    extra_info = extra_info or {}
    lean_project_dir = extra_info.get("lean_project_dir", ".")
    repl_binary = extra_info.get("repl_binary", None)
    compile_timeout = extra_info.get("compile_timeout", 120.0)
    check_axioms = extra_info.get("check_axioms", True)

    try:
        try:
            import fort_lean_shim  # noqa: F401 — registers fort.* and tools.* modules
        except ImportError:
            pass
        try:
            from fort.tools.execution.lean import LeanProofChecker, LeanRepl, LeanReplConfig
        except ImportError:
            from tools.execution.lean import LeanProofChecker, LeanRepl, LeanReplConfig

        # Use direct binary path with discovered LEAN_PATH
        if repl_binary:
            repl_command = [repl_binary]
        else:
            repl_command = ["lake", "exe", "repl"]

        lean_path = _discover_lean_path(lean_project_dir)
        env = {"LEAN_PATH": lean_path} if lean_path else {}

        repl_config = LeanReplConfig(
            cwd=lean_project_dir,
            repl_command=repl_command,
            request_timeout=compile_timeout,
            startup_timeout=300.0,
            env=env,
        )
        repl = LeanRepl(config=repl_config)
        repl.start()
        try:
            checker = LeanProofChecker(repl=repl, check_axioms=check_axioms)
            result = checker.check_snippets([lean_code], timeout=compile_timeout)
            return {
                "score": 1.0 if result.valid else 0.0,
                "valid": result.valid,
                "compiler_output": result.compiler_output,
                "reason": result.reason,
            }
        finally:
            repl.close()

    except ImportError:
        logger.error("fort package not available. Cannot verify Lean proofs.")
        return {"score": 0.0, "valid": False, "compiler_output": "fort package not installed."}
    except Exception as e:
        logger.warning(f"Lean proof verification failed: {e}")
        return {"score": 0.0, "valid": False, "compiler_output": str(e)}
