"""X5 — Segment-Grounded Cross-Attention (SGCA) for ViT5/T5."""

from __future__ import annotations

import itertools

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers.models.t5.modeling_t5 import T5Attention

SUPPORTED_TRANSFORMERS = ("4.46.",)
SENTENCE_ENDERS = (".", "!", "?", "…")

_SEG_CACHE: dict[tuple[int, torch.device], dict[str, torch.Tensor]] = {}
_UID = itertools.count()


class SegmentGrounding(nn.Module):
    """Builds contextualized segment representations, shared by every patched decoder layer."""

    def __init__(self, d_model: int, n_heads: int, d_kv: int, cfg: dict):
        super().__init__()
        self._uid = next(_UID)
        self.d_seg = int(cfg.get("d_seg", 256))
        self.max_segments = int(cfg.get("max_segments", 64))
        self.mode = str(cfg.get("mode", "sentence"))
        self.chunk_size = int(cfg.get("chunk_size", 64))
        self.n_heads, self.d_kv = n_heads, d_kv

        self.in_proj = nn.Linear(d_model, self.d_seg)
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_seg,
            nhead=int(cfg.get("n_seg_heads", 4)),
            dim_feedforward=int(cfg.get("seg_ffn", 512)),
            dropout=float(cfg.get("dropout", 0.1)),
            batch_first=True,
            norm_first=True,
        )
        self.seg_encoder = nn.TransformerEncoder(layer, num_layers=int(cfg.get("n_seg_layers", 2)))
        self.key_proj = nn.Linear(self.d_seg, n_heads * d_kv)

        self.register_buffer("boundary_mask", torch.zeros(0, dtype=torch.bool), persistent=False)

    def _entry(self, device=None) -> dict | None:
        if device is not None:
            return _SEG_CACHE.get((self._uid, device))
        own = _SEG_CACHE.get((self._uid, self.in_proj.weight.device))
        if own is not None:
            return own
        mine = [v for (uid, _), v in _SEG_CACHE.items() if uid == self._uid]
        return mine[0] if len(mine) == 1 else None

    def _cached(self, name: str):
        entry = self._entry()
        return entry[name] if entry is not None else None

    @property
    def _seg_ids(self):
        return self._cached("seg_ids")

    @property
    def _seg_states(self):
        return self._cached("seg_states")

    @property
    def _seg_mask(self):
        return self._cached("seg_mask")

    @property
    def _seg_keys(self):
        return self._cached("seg_keys")

    def install_boundaries(self, tokenizer) -> int:
        """Mark vocabulary items that end a sentence. Done once, at patch time."""
        vocab_size = len(tokenizer)
        mask = torch.zeros(vocab_size, dtype=torch.bool)
        for tid in range(vocab_size):
            piece = tokenizer.convert_ids_to_tokens(tid)
            if piece is None:
                continue
            text = piece.replace("▁", "").strip()
            if text and text[-1] in SENTENCE_ENDERS:
                mask[tid] = True
        self.boundary_mask = mask
        return int(mask.sum())

    def _segment_ids(self, input_ids, attention_mask):
        """(B,S) segment index per position; padding takes the last valid index."""
        if self.mode == "fixed":
            pos = torch.arange(input_ids.shape[1], device=input_ids.device)
            seg = (pos // self.chunk_size).unsqueeze(0).expand_as(input_ids).clone()
        else:
            bm = self.boundary_mask.to(input_ids.device)
            is_end = bm[input_ids.clamp(max=bm.shape[0] - 1)] & attention_mask.bool()
            seg = torch.cumsum(is_end.long(), dim=1) - is_end.long()
        seg = seg.clamp(max=self.max_segments - 1)
        seg = torch.where(attention_mask.bool(), seg, torch.zeros_like(seg))
        return seg

    def build(self, input_ids, attention_mask, encoder_hidden) -> None:
        """Pool encoder states into segments and contextualize them. Called once per forward."""
        seg_ids = self._segment_ids(input_ids, attention_mask)
        b, s = seg_ids.shape
        m = self.max_segments

        h = self.in_proj(encoder_hidden)
        valid = attention_mask.bool().unsqueeze(-1)
        h = h * valid

        idx = seg_ids.unsqueeze(-1).expand(-1, -1, self.d_seg)
        summed = torch.zeros(b, m, self.d_seg, device=h.device, dtype=h.dtype)
        summed.scatter_add_(1, idx, h)
        counts = torch.zeros(b, m, device=h.device, dtype=h.dtype)
        counts.scatter_add_(1, seg_ids, attention_mask.to(h.dtype))
        seg_mask = counts > 0
        pooled = summed / counts.clamp_min(1.0).unsqueeze(-1)

        states = self.seg_encoder(pooled, src_key_padding_mask=~seg_mask)
        states = torch.nan_to_num(states) * seg_mask.unsqueeze(-1)

        keys = self.key_proj(states).view(b, m, self.n_heads, self.d_kv).transpose(1, 2)

        _SEG_CACHE[(self._uid, keys.device)] = {
            "seg_ids": seg_ids, "seg_states": states, "seg_mask": seg_mask, "seg_keys": keys,
        }

    @staticmethod
    def _expand_to(t, batch: int):
        """Re-expand a cached (B0, ...) tensor to a beam-expanded batch."""
        if t is None or t.shape[0] == batch:
            return t
        if batch % t.shape[0] != 0:
            raise RuntimeError(
                f"segment cache batch {t.shape[0]} does not divide the attention batch {batch}; "
                "the encoder wrapper did not run for this forward pass."
            )
        return t.repeat_interleave(batch // t.shape[0], dim=0)

    def for_batch(self, batch: int, device=None):
        """Segmentation for the current forward, on `device`."""
        entry = self._entry(device)
        if entry is None:
            return None
        return (
            self._expand_to(entry["seg_ids"], batch),
            self._expand_to(entry["seg_mask"], batch),
            self._expand_to(entry["seg_keys"], batch),
        )

    def clear(self):
        for key in [k for k in _SEG_CACHE if k[0] == self._uid]:
            del _SEG_CACHE[key]


class SegmentGroundedT5Attention(T5Attention):
    """T5 cross-attention factorized through a segment-selection latent."""

    def __init__(self, config, layer_idx=None, grounding: SegmentGrounding | None = None,
                 init_gate: float = -2.0, init_lambda: float = -2.0):
        super().__init__(config, has_relative_attention_bias=False, layer_idx=layer_idx)
        self.grounding = grounding
        self.w_seg = nn.Parameter(torch.full((self.n_heads,), float(init_gate)))
        self.lam = nn.Parameter(torch.full((self.n_heads,), float(init_lambda)))
        self._seg_coverage = None
        self.store_alpha = False
        self.last_alpha = None
        self.last_seg_coverage = None

    def reset_coverage(self):
        self._seg_coverage = None

    def reorder_coverage(self, beam_idx):
        if self._seg_coverage is not None:
            self._seg_coverage = self._seg_coverage.index_select(
                0, beam_idx.to(self._seg_coverage.device)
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

        seg = (self.grounding.for_batch(batch_size, hidden_states.device)
               if self.grounding is not None else None)
        if is_cross_attention and seg is not None:
            seg_ids, seg_mask, seg_keys = seg
            if not reused_cross_kv:
                self._seg_coverage = None

            seg_logits = torch.matmul(query_states, seg_keys.transpose(3, 2)).float()
            neg_inf = torch.finfo(seg_logits.dtype).min
            seg_logits = seg_logits.masked_fill(~seg_mask[:, None, None, :], neg_inf)

            a0 = F.softmax(seg_logits, dim=-1)
            if seq_length > 1:
                seg_cov = torch.cumsum(a0, dim=-2) - a0
            elif self._seg_coverage is None:
                seg_cov = torch.zeros_like(a0)
            else:
                seg_cov = self._seg_coverage.unsqueeze(-2)

            penalty = F.softplus(self.w_seg.float().view(1, -1, 1, 1)) * torch.log1p(
                seg_cov.clamp_min(0)
            )
            alpha = F.softmax(seg_logits - penalty, dim=-1)

            if self.store_alpha:
                self.last_alpha = alpha.detach()
                self.last_seg_coverage = seg_cov.detach()

            log_alpha = torch.log(alpha.clamp_min(1e-9))
            gathered = log_alpha.gather(
                -1, seg_ids[:, None, None, :].expand(-1, self.n_heads, seq_length, -1)
            )
            scores = scores + (F.softplus(self.lam.float().view(1, -1, 1, 1)) * gathered).type_as(scores)

            if seq_length == 1:
                prev = 0.0 if self._seg_coverage is None else self._seg_coverage
                self._seg_coverage = (prev + a0.squeeze(-2)).detach()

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
    if spec in (None, "all"):
        return list(range(n_layers))
    if isinstance(spec, str) and spec.startswith("last:"):
        return list(range(max(0, n_layers - int(spec.split(":", 1)[1])), n_layers))
    if isinstance(spec, (list, tuple)):
        bad = [i for i in spec if not 0 <= int(i) < n_layers]
        if bad:
            raise ValueError(f"segments.layers out of range for {n_layers} decoder layers: {bad}")
        return [int(i) for i in spec]
    raise ValueError(f"unrecognised segments.layers: {spec!r} (use 'all', 'last:<k>', or a list)")


def apply_segment_grounding(model, seg_cfg: dict, tokenizer) -> dict:
    """Install the shared segment encoder and swap decoder cross-attention, in place."""
    if not any(transformers.__version__.startswith(v) for v in SUPPORTED_TRANSFORMERS):
        raise RuntimeError(
            f"src/models/segment_grounding.py copies T5Attention.forward from transformers "
            f"{SUPPORTED_TRANSFORMERS[0]}x, but transformers {transformers.__version__} is "
            "installed. Pin transformers==4.46.3 (requirements.txt) or port the forward body."
        )

    cfg = model.config
    grounding = SegmentGrounding(cfg.d_model, cfg.num_heads, cfg.d_kv, seg_cfg)
    n_boundary = grounding.install_boundaries(tokenizer) if seg_cfg.get("mode", "sentence") != "fixed" else 0
    if seg_cfg.get("mode", "sentence") != "fixed" and n_boundary == 0:
        raise RuntimeError(
            "segments.mode is 'sentence' but no sentence-ending tokens were found in the "
            "tokenizer vocabulary, so every document would collapse to one segment. Use "
            "segments.mode: fixed, or check the tokenizer."
        )
    model.get_encoder().segment_grounding = grounding
    object.__setattr__(model, "segment_grounding", grounding)

    init_gate = float(seg_cfg.get("init_gate", -2.0))
    init_lambda = float(seg_cfg.get("init_lambda", -2.0))
    layers = _resolve_layers(seg_cfg.get("layers", "all"), len(model.decoder.block))

    for idx in layers:
        cross = model.decoder.block[idx].layer[1]
        old = cross.EncDecAttention
        new = SegmentGroundedT5Attention(cfg, layer_idx=old.layer_idx, grounding=None,
                                         init_gate=init_gate, init_lambda=init_lambda)
        new.load_state_dict(old.state_dict(), strict=False)
        new.to(device=old.q.weight.device, dtype=old.q.weight.dtype)
        object.__setattr__(new, "grounding", grounding)
        cross.EncDecAttention = new

    grounding.to(device=model.shared.weight.device).float()
    _install_encoder_hook(model)
    _install_beam_reorder_hook(model)
    _install_state_dict_migration(model)

    n_new = sum(p.numel() for p in grounding.parameters())
    n_new += sum(m.w_seg.numel() + m.lam.numel() for m in model.modules()
                 if isinstance(m, SegmentGroundedT5Attention))
    n_total = sum(p.numel() for p in model.parameters())
    return {
        "layers_patched": layers,
        "n_layers_patched": len(layers),
        "mode": grounding.mode,
        "d_seg": grounding.d_seg,
        "max_segments": grounding.max_segments,
        "n_boundary_tokens": n_boundary,
        "init_gate": init_gate,
        "init_lambda": init_lambda,
        "new_params": n_new,
        "new_params_pct": round(100.0 * n_new / max(1, n_total), 4),
    }


def _install_encoder_hook(model) -> None:
    """Build the segmentation whenever the encoder runs."""
    if getattr(model, "_segment_encoder_hook_installed", False):
        return

    def _hook(module, args, kwargs, output):
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        if input_ids is None:
            return
        am = kwargs.get("attention_mask", args[1] if len(args) > 1 else None)
        if am is None:
            am = torch.ones_like(input_ids)
        hidden = getattr(output, "last_hidden_state", None)
        if hidden is None:
            hidden = output[0]
        module.segment_grounding.build(input_ids, am, hidden)

    model.get_encoder().register_forward_hook(_hook, with_kwargs=True)
    model._segment_encoder_hook_installed = True


def _install_beam_reorder_hook(model) -> None:
    if getattr(model, "_segment_reorder_installed", False):
        return
    original = model._reorder_cache

    def _reorder_cache(past_key_values, beam_idx):
        for module in model.modules():
            if isinstance(module, SegmentGroundedT5Attention):
                module.reorder_coverage(beam_idx)
        return original(past_key_values, beam_idx)

    model._reorder_cache = _reorder_cache
    model._segment_reorder_installed = True


def _install_state_dict_migration(model) -> None:
    """Accept checkpoints written before the segment encoder moved under the encoder."""
    if getattr(model, "_segment_state_dict_migration_installed", False):
        return

    def _pre_hook(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                  error_msgs):
        old, new = f"{prefix}segment_grounding.", f"{prefix}encoder.segment_grounding."
        for key in [k for k in state_dict if k.startswith(old)]:
            state_dict[new + key[len(old):]] = state_dict.pop(key)

    model._register_load_state_dict_pre_hook(_pre_hook)
    model._segment_state_dict_migration_installed = True


def reset_segment_state(model) -> None:
    for module in model.modules():
        if isinstance(module, SegmentGroundedT5Attention):
            module.reset_coverage()
    if hasattr(model, "segment_grounding"):
        model.segment_grounding.clear()
