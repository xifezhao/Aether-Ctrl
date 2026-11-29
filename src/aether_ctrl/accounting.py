"""Exact weight traffic, KV cache, and resident working-set RAM accounting.

Implements Section 3.2 (Eqs. 2, 3, and 4) of AETHER-Ctrl:
  - Strict separation of resident-only `embed` (M_embed) vs. per-token bus traffic.
  - Fixed-traffic locked set F: 4-bit `lm_head` + locked GQA W_K, W_V (>= 3-bit).
  - Elastic module set U: 5L modules per layer (W_Q, W_O, W_gate, W_up, W_down).
  - Amortized group-metadata overhead nu_meta(b) bits/weight.
  - Unified RAM-derived single-step ceiling Phi_RAM(S) (Eq. 4).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np

# Five elastic linear modules per Transformer layer (Section 3.2)
ELASTIC_MODULES_PER_LAYER: Tuple[str, ...] = (
    "W_Q",
    "W_O",
    "W_gate",
    "W_up",
    "W_down",
)
BYTES_PER_GIB: float = float(1024**3)


def nu_meta_bits(bit_width: int, mode: str = "fp8_fp16_two_level") -> float:
    """Amortized group-metadata overhead nu_meta(b) in bits per weight (Sec. 3.2).

    Args:
        bit_width: Active bit-width in {2, 3, 4}.
        mode: Either "fp8_fp16_two_level" ({0.1875, 0.2500, 0.3125}) or
              "fp16_g128" ({0.375, 0.500, 0.625}).
    """
    if mode == "fp8_fp16_two_level":
        table = {2: 0.1875, 3: 0.2500, 4: 0.3125}
    elif mode == "fp16_g128":
        table = {2: 0.3750, 3: 0.5000, 4: 0.6250}
    else:
        raise ValueError(f"Unknown metadata mode: {mode}")
    if bit_width not in table:
        raise ValueError(f"Unsupported bit_width={bit_width}; expected one of {{2, 3, 4}}")
    return table[bit_width]


@dataclass(frozen=True)
class ModelSpec:
    """Transformer GQA architecture specification."""

    name: str
    num_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    d_head: int
    d_ff: int
    vocab_size: int
    embed_bits: int = 8
    lm_head_bits: int = 4
    kv_proj_locked_bits: int = 3
    kv_cache_bytes_per_elem: int = 2
    runtime_buffer_gib: float = 0.35
    metadata_mode: str = "fp8_fp16_two_level"
    hf_id: str = "Qwen/Qwen2.5-3B-Instruct"

    @classmethod
    def from_dict(cls, key: str, d: Dict) -> "ModelSpec":
        return cls(
            name=d.get("display_name", key),
            num_layers=int(d["num_layers"]),
            d_model=int(d["d_model"]),
            n_heads=int(d["n_heads"]),
            n_kv_heads=int(d["n_kv_heads"]),
            d_head=int(d["d_head"]),
            d_ff=int(d["d_ff"]),
            vocab_size=int(d["vocab_size"]),
            embed_bits=int(d.get("embed_bits", 8)),
            lm_head_bits=int(d.get("lm_head_bits", 4)),
            kv_proj_locked_bits=int(d.get("kv_proj_locked_bits", 3)),
            kv_cache_bytes_per_elem=int(d.get("kv_cache_bytes_per_elem", 2)),
            runtime_buffer_gib=float(d.get("runtime_buffer_gib", 0.35)),
            metadata_mode=str(d.get("metadata_mode", "fp8_fp16_two_level")),
            hf_id=str(d.get("hf_id", "Qwen/Qwen2.5-3B-Instruct")),
        )

    def module_param_counts_per_layer(self) -> np.ndarray:
        """Parameter counts N_u for the 5 elastic modules in one layer."""
        d_q = self.n_heads * self.d_head
        n_q = self.d_model * d_q
        n_o = d_q * self.d_model
        n_gate = self.d_model * self.d_ff
        n_up = self.d_model * self.d_ff
        n_down = self.d_ff * self.d_model
        return np.array([n_q, n_o, n_gate, n_up, n_down], dtype=np.float64)

    def kv_proj_params_per_layer(self) -> float:
        """Parameter count of W_K + W_V in a single GQA layer."""
        d_kv = self.n_kv_heads * self.d_head
        return float(2 * self.d_model * d_kv)

    def kv_proj_fraction_of_layer(self) -> float:
        """Fraction of per-layer linear weights belonging to W_K + W_V (~6.3% for Llama-3.2-3B)."""
        kv = self.kv_proj_params_per_layer()
        elastic = float(np.sum(self.module_param_counts_per_layer()))
        return kv / (kv + elastic)


class TrafficAccountant:
    """Exact byte-level traffic and working-set RAM accountant (Eqs. 2–4)."""

    def __init__(self, spec: ModelSpec, lock_kv: bool = True) -> None:
        self.spec = spec
        self.lock_kv = lock_kv
        self.L = spec.num_layers
        self.layer_elastic_params = spec.module_param_counts_per_layer()  # shape (5,)
        self.elastic_params = np.tile(self.layer_elastic_params, (self.L, 1))  # shape (L, 5)
        self.total_elastic_params = float(np.sum(self.elastic_params))
        self.total_kv_proj_params = float(self.L * spec.kv_proj_params_per_layer())
        self.total_lm_head_params = float(spec.vocab_size * spec.d_model)
        self.total_embed_params = float(spec.vocab_size * spec.d_model)

        # Resident-only embedding footprint (bytes)
        self.m_embed_bytes = self.total_embed_params * (spec.embed_bits / 8.0)
        self.m_rt_bytes = spec.runtime_buffer_gib * BYTES_PER_GIB

        # Fixed-traffic locked set F (bytes per decode step)
        b_head = spec.lm_head_bits
        self.phi_head_bytes = (
            self.total_lm_head_params
            * (b_head + nu_meta_bits(b_head, spec.metadata_mode))
            / 8.0
        )
        b_kv = spec.kv_proj_locked_bits
        self.phi_kv_proj_bytes = (
            self.total_kv_proj_params
            * (b_kv + nu_meta_bits(b_kv, spec.metadata_mode))
            / 8.0
        )
        self.phi_fixed_bytes = self.phi_head_bytes + self.phi_kv_proj_bytes

        # Precompute per-module bytes for b in {2, 3, 4} -> shape (5, 3)
        self.layer_module_bytes = np.zeros((5, 3), dtype=np.float64)
        for idx, b in enumerate((2, 3, 4)):
            eff_b = b + nu_meta_bits(b, spec.metadata_mode)
            self.layer_module_bytes[:, idx] = self.layer_elastic_params * (eff_b / 8.0)

    def elastic_layer_bytes(self, beta_l: Sequence[int]) -> float:
        """Single-layer elastic weight traffic Phi_{W,l}(beta_l) in bytes."""
        total = 0.0
        for j, b in enumerate(beta_l):
            total += float(self.layer_module_bytes[j, int(b) - 2])
        return total

    def elastic_weight_bytes(self, beta: np.ndarray) -> float:
        """Total elastic weight traffic sum_l Phi_{W,l}(beta_l) in bytes."""
        b_arr = np.asarray(beta, dtype=np.int64)
        if b_arr.shape != (self.L, 5):
            raise ValueError(f"Expected beta shape {(self.L, 5)}, got {b_arr.shape}")
        idx = b_arr - 2
        # Vectorized lookup: layer_module_bytes[j, idx[l, j]]
        cols = np.arange(5)[None, :]
        return float(np.sum(self.layer_module_bytes[cols, idx]))

    def phi_w(self, beta: np.ndarray) -> float:
        """Total single-token weight traffic Phi_W(beta) (Eq. 2) in bytes."""
        return self.phi_fixed_bytes + self.elastic_weight_bytes(beta)

    def phi_kv_store(self, seq_len: int) -> float:
        """Exogenous KV cache resident storage footprint Phi_KV^store(S) in bytes."""
        # 2 (K and V) * L * N_kv * d_k * S * bytes_per_elem
        return float(
            2
            * self.L
            * self.spec.n_kv_heads
            * self.spec.d_head
            * seq_len
            * self.spec.kv_cache_bytes_per_elem
        )

    def phi_kv_read(self, seq_len: int, sparse_ratio: float = 1.0) -> float:
        """Exogenous KV cache per-token read traffic Phi_KV^read(S) in bytes."""
        return self.phi_kv_store(seq_len) * float(sparse_ratio)

    def phi_tot(self, beta: np.ndarray, seq_len: int, sparse_ratio: float = 1.0) -> float:
        """Total per-token memory traffic Phi_tot(beta, S) (Eq. 3) in bytes."""
        return self.phi_w(beta) + self.phi_kv_read(seq_len, sparse_ratio=sparse_ratio)

    def phi_ram(self, seq_len: int, m_avail_gib: float, sparse_ratio: float = 1.0) -> float:
        """RAM-derived single-step ceiling Phi_RAM(S) (Eq. 4) in bytes.

        Enforcing Phi_tot(beta, S) <= Phi_RAM(S) is algebraically equivalent to
        M_embed + Phi_W(beta) + Phi_KV^store(S) + M_rt <= M_avail.
        """
        m_avail_bytes = float(m_avail_gib) * BYTES_PER_GIB
        return (
            m_avail_bytes
            - self.m_embed_bytes
            - self.m_rt_bytes
            - self.phi_kv_store(seq_len)
        ) + self.phi_kv_read(seq_len, sparse_ratio=sparse_ratio)

    def resident_working_set_bytes(self, beta: np.ndarray, seq_len: int) -> float:
        """Total active resident working set M_embed + Phi_W(beta) + Phi_KV^store(S) + M_rt."""
        return self.m_embed_bytes + self.phi_w(beta) + self.phi_kv_store(seq_len) + self.m_rt_bytes

    def phi_min(self, seq_len: int, sparse_ratio: float = 1.0) -> float:
        """All-2-bit floor Phi_min(S) in bytes."""
        return self.phi_tot(np.full((self.L, 5), 2, dtype=np.int64), seq_len, sparse_ratio)

    def phi_max(self, seq_len: int, sparse_ratio: float = 1.0) -> float:
        """All-4-bit ceiling Phi_max(S) in bytes."""
        return self.phi_tot(np.full((self.L, 5), 4, dtype=np.int64), seq_len, sparse_ratio)

    def effective_avg_bpw(self, beta: np.ndarray) -> float:
        """Effective average bits-per-weight across all streamed linear weights (F + U)."""
        total_params = self.total_lm_head_params + self.total_kv_proj_params + self.total_elastic_params
        return (self.phi_w(beta) * 8.0) / total_params

    def elastic_budget_from_total(self, phi_budget_bytes: float, seq_len: int, sparse_ratio: float = 1.0) -> float:
        """Compute Phi_{W,budget} = Phi_{budget,k} - Phi_F - Phi_KV^read(S_k) (Eq. 17)."""
        return float(phi_budget_bytes) - self.phi_fixed_bytes - self.phi_kv_read(seq_len, sparse_ratio)
