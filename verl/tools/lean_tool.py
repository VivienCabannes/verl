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

"""Lean proof verification tool wrapping fort's LeanProofChecker."""

import asyncio
import logging
import time
from typing import Any, Optional

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import (
    OpenAIFunctionParametersSchema,
    OpenAIFunctionPropertySchema,
    OpenAIFunctionSchema,
    OpenAIFunctionToolSchema,
    ToolResponse,
)

logger = logging.getLogger(__name__)


class LeanVerifyTool(BaseTool):
    """Tool that verifies Lean 4 proofs using fort's LeanProofChecker.

    Config keys:
        lean_project_dir (str): Path to the Lean project directory (cwd for the REPL).
        compile_timeout (float): Timeout in seconds for compilation. Default 120.
        check_axioms (bool): Whether to verify only standard axioms are used. Default True.
    """

    _checker = None
    _repl = None

    def __init__(self, config: dict, tool_schema: Optional[OpenAIFunctionToolSchema] = None):
        if tool_schema is None:
            tool_schema = self.get_openai_tool_schema()
        super().__init__(config=config, tool_schema=tool_schema)
        self.lean_project_dir = config.get("lean_project_dir", ".")
        self.compile_timeout = config.get("compile_timeout", 120.0)
        self.check_axioms = config.get("check_axioms", True)

    @staticmethod
    def get_openai_tool_schema() -> OpenAIFunctionToolSchema:
        return OpenAIFunctionToolSchema(
            type="function",
            function=OpenAIFunctionSchema(
                name="lean_verify",
                description=(
                    "Verify a Lean 4 proof by compiling it. "
                    "Returns whether the proof is valid and any compiler diagnostics."
                ),
                parameters=OpenAIFunctionParametersSchema(
                    type="object",
                    properties={
                        "code": OpenAIFunctionPropertySchema(
                            type="string",
                            description="The Lean 4 code to verify.",
                        ),
                        "timeout": OpenAIFunctionPropertySchema(
                            type="number",
                            description="Timeout in seconds for compilation. Defaults to config value.",
                        ),
                    },
                    required=["code"],
                ),
            ),
        )

    def _get_checker(self):
        """Lazily initialize the LeanProofChecker and REPL."""
        if self._checker is None:
            try:
                import fort_lean_shim  # noqa: F401
            except ImportError:
                pass
            from fort.tools.execution.lean import LeanProofChecker, LeanRepl, LeanReplConfig

            repl_config = LeanReplConfig(cwd=self.lean_project_dir)
            self._repl = LeanRepl(config=repl_config)
            self._repl.start()
            self._checker = LeanProofChecker(repl=self._repl, check_axioms=self.check_axioms)
        return self._checker

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        """Execute Lean proof verification.

        Args:
            instance_id: Tool instance ID.
            parameters: Must contain "code" (str). Optional "timeout" (float).

        Returns:
            (ToolResponse with compiler feedback, reward 1.0 if valid else 0.0, metrics dict)
        """
        code = parameters.get("code", "")
        timeout = parameters.get("timeout", self.compile_timeout)

        if not code.strip():
            return (
                ToolResponse(text="Error: empty code provided."),
                0.0,
                {"valid": False, "reason": "empty_code"},
            )

        start_time = time.monotonic()
        try:
            checker = self._get_checker()
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: checker.check_snippets([code], timeout=timeout),
            )
            elapsed = time.monotonic() - start_time

            reward = 1.0 if result.valid else 0.0
            feedback_parts = [f"Valid: {result.valid}"]
            if result.reason:
                feedback_parts.append(f"Reason: {result.reason}")
            if result.compiler_output:
                feedback_parts.append(f"Compiler output:\n{result.compiler_output}")

            metrics = {
                "valid": result.valid,
                "reason": result.reason,
                "execution_time": elapsed,
                "exit_code": result.exit_code,
            }

            return ToolResponse(text="\n".join(feedback_parts)), reward, metrics

        except Exception as e:
            elapsed = time.monotonic() - start_time
            logger.warning(f"Lean verification failed for instance {instance_id}: {e}")
            return (
                ToolResponse(text=f"Lean verification error: {e}"),
                0.0,
                {"valid": False, "reason": "exception", "error": str(e), "execution_time": elapsed},
            )

    async def release(self, instance_id: str, **kwargs) -> None:
        """Release is a no-op; REPL is shared across calls."""
        pass

    def shutdown(self):
        """Shut down the REPL when the tool is no longer needed."""
        if self._repl is not None:
            self._repl.close()
            self._repl = None
            self._checker = None
