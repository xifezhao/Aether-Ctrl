"""Deterministic mixed multi-turn chat, JSON/tool-calling, and math/code workload stream."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass(frozen=True)
class WorkloadStep:
    step_idx: int
    time_s: float
    seq_len: int
    turn_type: str              # "chat" | "json_tool" | "math_code"
    in_json_tool_state: bool
    in_math_code_vocab: bool
    norm_entropy: float         # Top-64 normalized entropy in [0, 1]


class MixedWorkloadStream:
    """Generates reproducible 10-minute mixed chat + agentic tool-calling decoding streams."""

    def __init__(
        self,
        duration_s: float = 600.0,
        dt_s: float = 2.0,
        base_context_len: int = 2048,
        max_context_len: int = 4096,
        seed: int = 42,
    ) -> None:
        self.duration_s = float(duration_s)
        self.dt_s = float(dt_s)
        self.num_steps = int(round(duration_s / dt_s))
        self.base_context_len = int(base_context_len)
        self.max_context_len = int(max_context_len)
        self.rng = np.random.default_rng(seed)

    def generate(self) -> List[WorkloadStep]:
        """Generate a deterministic sequence of control-period workload descriptors."""
        steps: List[WorkloadStep] = []
        seq_len = self.base_context_len

        # Alternating multi-turn segments: chat (40%), json_tool (40%), math_code (20%)
        segment_types = ["chat", "json_tool", "chat", "math_code", "json_tool"]
        seg_len_steps = 15  # 30 s per conversational/agentic turn

        for k in range(self.num_steps):
            turn_type = segment_types[(k // seg_len_steps) % len(segment_types)]
            in_json = turn_type == "json_tool"
            in_math = turn_type == "math_code"

            # Structured JSON keys often have lower entropy yet high failure risk (Sec. 5.2)
            if in_json:
                ent = float(np.clip(self.rng.normal(0.32, 0.08), 0.05, 0.95))
            elif in_math:
                ent = float(np.clip(self.rng.normal(0.45, 0.10), 0.10, 0.95))
            else:
                ent = float(np.clip(self.rng.normal(0.58, 0.12), 0.15, 0.95))

            # Context grows gradually across turns and wraps at max_context_len
            seq_len = self.base_context_len + int(((k * 28) % (self.max_context_len - self.base_context_len)))

            steps.append(
                WorkloadStep(
                    step_idx=k,
                    time_s=k * self.dt_s,
                    seq_len=seq_len,
                    turn_type=turn_type,
                    in_json_tool_state=in_json,
                    in_math_code_vocab=in_math,
                    norm_entropy=ent,
                )
            )
        return steps
