"""X4 — Coverage-Aware Cross-Attention (CACA) for ViT5/T5."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers.models.t5.modeling_t5 import T5Attention

SUPPORTED_TRANSFORMERS = ("4.46.",)


class CoverageGate(nn.Module):
    """Per-head gate producing the additive coverage bias."""

    def __init__(self, n_heads: int, d_kv: int, init_gate: float = -2.0):
        super().__init__()
        self.n_heads = n_heads
        self.w_c = nn.Parameter(torch.full((n_heads,), float(init_gate)))
        self.u = nn.Parameter(torch.zeros(n_heads, d_kv))
        self.v = nn.Parameter(torch.zeros(n_heads, d_kv))

    def forward(self, query_states, key_states, coverage):
        """query_states (B,H,T,Dk) · key_states (B,H,S,Dk) · coverage (B,H,T,S) -> bias (B,H,T,S)."""
        q = query_states.float()
        k = key_states.float()
        q_term = torch.einsum("bhtd,hd->bht", q, self.u.float()).unsqueeze(-1)
        k_term = torch.einsum("bhsd,hd->bhs", k, self.v.float()).unsqueeze(-2)
        strength = F.softplus(self.w_c.float().view(1, -1, 1, 1) + q_term + k_term)
        return -strength * torch.log1p(coverage.float().clamp_min(0))


class CoverageT5Attention(T5Attention):
    """T5Attention with a coverage state injected into the score computation."""

    def __init__(self, config, layer_idx=None, init_gate: float = -2.0):
        super().__init__(config, has_relative_attention_bias=False, layer_idx=layer_idx)
        self.coverage_gate = CoverageGate(self.n_heads, self.key_value_proj_dim, init_gate)
        self._coverage_state = None

    def reset_coverage(self):
        self._coverage_state = None

    def reorder_coverage(self, beam_idx):
        """Beam search permutes the batch between steps; the coverage buffer must follow."""
        if self._coverage_state is not None:
            self._coverage_state = self._coverage_state.index_select(
                0, beam_idx.to(self._coverage_state.device)
            )

    def forward(
        self,
        hidden_states,
        mask=None,
        key_value_states=None,
        position_bias=None,
        past_key_value=None,
        layer_head_mask=None,
        query_length=None,
        use_cache=False,
        output_attentions=False,
        cache_position=None,
    ):
        batch_size, seq_length = hidden_states.shape[:2]
        is_cross_attention = key_value_states is not None

        query_states = self.q(hidden_states)
        query_states = query_states.view(batch_size, -1, self.n_heads, self.key_value_proj_dim).transpose(1, 2)

        if past_key_value is not None:
            is_updated = past_key_value.is_updated.get(self.layer_idx)
            if is_cross_attention:
                curr_past_key_value = past_key_value.cross_attention_cache
            else:
                curr_past_key_value = past_key_value.self_attention_cache

        current_states = key_value_states if is_cross_attention else hidden_states
        reused_cross_kv = is_cross_attention and past_key_value is not None and is_updated
        if reused_cross_kv:
            key_states = curr_past_key_value.key_cache[self.layer_idx]
            value_states = curr_past_key_value.value_cache[self.layer_idx]
        else:
            key_states = self.k(current_states)
            value_states = self.v(current_states)
            key_states = key_states.view(batch_size, -1, self.n_heads, self.key_value_proj_dim).transpose(1, 2)
            value_states = value_states.view(batch_size, -1, self.n_heads, self.key_value_proj_dim).transpose(1, 2)

            if past_key_value is not None:
                cache_position = cache_position if not is_cross_attention else None
                key_states, value_states = curr_past_key_value.update(
                    key_states, value_states, self.layer_idx, {"cache_position": cache_position}
                )
                if is_cross_attention:
                    past_key_value.is_updated[self.layer_idx] = True

        scores = torch.matmul(query_states, key_states.transpose(3, 2))

        if position_bias is None:
            key_length = key_states.shape[-2]
            real_seq_length = query_length if query_length is not None else cache_position[-1] + 1
            if not self.has_relative_attention_bias:
                position_bias = torch.zeros(
                    (1, self.n_heads, seq_length, key_length), device=scores.device, dtype=scores.dtype
                )
                if self.gradient_checkpointing and self.training:
                    position_bias.requires_grad = True
            else:
                position_bias = self.compute_bias(
                    real_seq_length, key_length, device=scores.device, cache_position=cache_position
                )
                position_bias = position_bias[:, :, -seq_length:, :]

            if mask is not None:
                causal_mask = mask[:, :, :, : key_states.shape[-2]]
                position_bias = position_bias + causal_mask

        if self.pruned_heads:
            mask = torch.ones(position_bias.shape[1])
            mask[list(self.pruned_heads)] = 0
            position_bias_masked = position_bias[:, mask.bool()]
        else:
            position_bias_masked = position_bias

        scores += position_bias_masked

        if is_cross_attention:
            if not reused_cross_kv:
                self._coverage_state = None

            a0 = F.softmax(scores.float(), dim=-1)

            if seq_length > 1:
                coverage = torch.cumsum(a0, dim=-2) - a0
            else:
                if self._coverage_state is None:
                    coverage = torch.zeros_like(a0)
                else:
                    coverage = self._coverage_state.unsqueeze(-2)

            scores = scores + self.coverage_gate(query_states, key_states, coverage).type_as(scores)

            if seq_length == 1:
                prev = 0.0 if self._coverage_state is None else self._coverage_state
                self._coverage_state = (prev + a0.squeeze(-2)).detach()

        attn_weights = nn.functional.softmax(scores.float(), dim=-1).type_as(scores)
        attn_weights = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)

        if layer_head_mask is not None:
            attn_weights = attn_weights * layer_head_mask

        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, -1, self.inner_dim)
        attn_output = self.o(attn_output)

        outputs = (attn_output, past_key_value, position_bias)
        if output_attentions:
            outputs = outputs + (attn_weights,)
        return outputs


def _resolve_layers(spec, n_layers: int) -> list[int]:
    """`all` | `last:<k>` | an explicit list of indices."""
    if spec in (None, "all"):
        return list(range(n_layers))
    if isinstance(spec, str) and spec.startswith("last:"):
        k = int(spec.split(":", 1)[1])
        return list(range(max(0, n_layers - k), n_layers))
    if isinstance(spec, (list, tuple)):
        bad = [i for i in spec if not 0 <= int(i) < n_layers]
        if bad:
            raise ValueError(f"coverage.layers out of range for {n_layers} decoder layers: {bad}")
        return [int(i) for i in spec]
    raise ValueError(f"unrecognised coverage.layers: {spec!r} (use 'all', 'last:<k>', or a list)")


def apply_coverage_attention(model, cov_cfg: dict) -> dict:
    """Swap decoder cross-attention for the coverage-aware variant, in place."""
    if not any(transformers.__version__.startswith(v) for v in SUPPORTED_TRANSFORMERS):
        raise RuntimeError(
            f"src/models/coverage_attention.py copies T5Attention.forward from transformers "
            f"{SUPPORTED_TRANSFORMERS[0]}x, but transformers {transformers.__version__} is "
            "installed. The cache/position_bias handling in that method is version-specific, so "
            "patching would silently produce wrong attention. Pin transformers==4.46.3 "
            "(requirements.txt) or port the forward body deliberately."
        )

    init_gate = float(cov_cfg.get("init_gate", -2.0))
    blocks = model.decoder.block
    layers = _resolve_layers(cov_cfg.get("layers", "all"), len(blocks))

    patched = 0
    for idx in layers:
        cross = model.decoder.block[idx].layer[1]
        old = cross.EncDecAttention
        new = CoverageT5Attention(model.config, layer_idx=old.layer_idx, init_gate=init_gate)
        new.load_state_dict(old.state_dict(), strict=False)
        new.to(device=old.q.weight.device, dtype=old.q.weight.dtype)
        new.coverage_gate.float()
        cross.EncDecAttention = new
        patched += 1

    _install_beam_reorder_hook(model)

    n_gate = sum(p.numel() for m in model.modules() if isinstance(m, CoverageGate)
                 for p in m.parameters())
    n_total = sum(p.numel() for p in model.parameters())
    return {
        "layers_patched": layers,
        "n_layers_patched": patched,
        "init_gate": init_gate,
        "gate_params": n_gate,
        "gate_params_pct": round(100.0 * n_gate / max(1, n_total), 4),
    }


def _install_beam_reorder_hook(model) -> None:
    """Make the model's `_reorder_cache` also permute every coverage buffer."""
    if getattr(model, "_coverage_reorder_installed", False):
        return
    original = model._reorder_cache

    def _reorder_cache(past_key_values, beam_idx):
        for module in model.modules():
            if isinstance(module, CoverageT5Attention):
                module.reorder_coverage(beam_idx)
        return original(past_key_values, beam_idx)

    model._reorder_cache = _reorder_cache
    model._coverage_reorder_installed = True


def reset_coverage(model) -> None:
    """Clear every coverage buffer."""
    for module in model.modules():
        if isinstance(module, CoverageT5Attention):
            module.reset_coverage()
