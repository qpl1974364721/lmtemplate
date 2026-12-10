"""0.4B DeltaNet language model (lmtemplate-style backbone).

Architecture references
-----------------------
* DeltaNet: "Parallelizing Linear Transformers with the Delta Rule over
  Sequence Length" (Yang et al., arXiv:2406.06484).  The chunked delta-rule
  kernel itself is reused from ``fla`` (``fla.layers.delta_net.DeltaNet``),
  which is the paper authors' own implementation, so this file only wires the
  kernel into a full network.
* Backbone: lmtemplate's pre-norm residual block
  (RMSNorm -> token mixer -> residual -> RMSNorm -> GatedMLP -> residual),
  with untied input embedding and LM head.

Unlike the eval branches of this repo, this module has no softmax-attention
fallback, no KV-cache / generation code and no fused cross-entropy: it is the
training-time definition of the model only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from fla.modules.mlp import GatedMLP


def init_weights(module: nn.Module, std: float = 0.02) -> None:
    """fla / HF style initialisation.

    ``fla.models.delta_net.modeling_delta_net.DeltaNetPreTrainedModel`` applies
    ``normal_(0, initializer_range=0.02)`` to every Linear and Embedding weight
    (biases zero).  PyTorch's defaults differ a lot here -- ``nn.Embedding`` is
    ``N(0, 1)`` and ``nn.Linear`` is Kaiming-uniform -- so a model built with
    plain defaults is not the same starting point as fla's reference.
    """
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=std)


@dataclass
class ModelConfig:
    """Model hyper-parameters (0.4B, 24 layers, hidden 1024, 8 heads)."""

    vocab_size: int = 32000
    n_layers: int = 24
    dim: int = 1024
    n_heads: int = 8
    expand_ratio: int = 4
    norm_eps: float = 1e-5

    # Input embedding and lm_head are intentionally NOT tied (same choice as
    # the other branches of this repo / the checkpoints already on the cluster).
    tie_word_embeddings: bool = False

    # Token mixer: "delta_net" (fla DeltaNet) 或 "kda" (fla KimiDeltaAttention).
    attn_impl: str = "delta_net"

    # --- DeltaNet hyper-parameters (fla.layers.delta_net.DeltaNet) ----------
    dn_mode: str = "chunk"          # "chunk" (parallel, for training) | "fused_recurrent"
    dn_expand_k: float = 1.0
    dn_expand_v: float = 1.0
    dn_use_gate: bool = False       # output gate (the paper's gated variant)
    dn_use_short_conv: bool = True  # short conv on q/k/v, important for quality
    dn_conv_size: int = 4
    dn_allow_neg_eigval: bool = False
    dn_qk_activation: str = "silu"
    dn_qk_norm: str = "l2"

    # --- KDA hyper-parameters (fla.layers.kda.KimiDeltaAttention) -----------
    kda_expand_v: float = 1.0
    kda_head_dim: int = 0           # 0 -> dim // n_heads
    kda_use_short_conv: bool = True
    kda_conv_size: int = 4
    # 门控上界：KDA 的 gate = -exp(A_log) * softplus(...)，A_log 无上界，
    # 漂到 ~85 后 chunk 内 cumsum 会溢出 fp32，一步 NaN 就毁掉整个 run。
    # safe_gate=True 时 gate 变成 lower_bound * sigmoid(exp(A_log)*(g+dt_bias))，
    # 天然落在 [lower_bound, 0)，永远不会溢出（还顺带开 M=16 TensorCore）。
    # 默认 False 是为了向后兼容：老 checkpoint 的 model_config 里没有这个键，
    # 取默认值时必须仍然按老公式重建，否则 eval 会静默算错。新 run 由 yaml 打开。
    kda_safe_gate: bool = False
    kda_lower_bound: float = -5.0   # 每步衰减最小 exp(-5)≈0.0067，对质量影响可忽略

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def max_position_embeddings(self) -> int:
        """Only for HF-style tooling (lm-eval reads it); the model has no RoPE."""
        return 4096

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class ModelOutput:
    logits: Optional[torch.Tensor] = None
    loss: Optional[torch.Tensor] = None


def _build_token_mixer(config: ModelConfig, layer_idx: int) -> nn.Module:
    """Instantiate the token mixer described by ``config.attn_impl``."""
    impl = config.attn_impl

    if impl == "delta_net":
        # Imported lazily so that importing this module does not require
        # triton/fla kernels to be available (e.g. for parameter counting).
        from fla.layers.delta_net import DeltaNet

        return DeltaNet(
            mode=config.dn_mode,
            hidden_size=config.dim,
            expand_k=config.dn_expand_k,
            expand_v=config.dn_expand_v,
            num_heads=config.n_heads,
            use_beta=True,
            use_gate=config.dn_use_gate,
            use_short_conv=config.dn_use_short_conv,
            conv_size=config.dn_conv_size,
            conv_bias=False,
            allow_neg_eigval=config.dn_allow_neg_eigval,
            layer_idx=layer_idx,
            qk_activation=config.dn_qk_activation,
            qk_norm=config.dn_qk_norm,
            norm_eps=config.norm_eps,
        )

    if impl == "kda":
        # KDA = delta rule + per-key-dim forgetting gate; the output gate is
        # fused into the chunk kernel so it cannot be disabled (same as the
        # upstream KimiDeltaAttention).  Signature verified against
        # fla/layers/kda.py: forward(hidden_states, attention_mask=None,
        # past_key_values=None, use_cache=False, ...) -> (o, None, cache).
        from fla.layers.kda import KimiDeltaAttention

        head_dim = config.kda_head_dim or (config.dim // config.n_heads)
        # 只有显式开启时才传 safe_gate/lower_bound：老版本 fla 的
        # KimiDeltaAttention 没有这两个参数（签名里带 **kwargs，会静默吞掉），
        # 所以这里先检查签名，避免"配了却没生效"。
        gate_kwargs = {}
        if config.kda_safe_gate:
            import inspect

            params = inspect.signature(KimiDeltaAttention.__init__).parameters
            if "safe_gate" not in params or "lower_bound" not in params:
                raise RuntimeError(
                    "当前 fla 的 KimiDeltaAttention 不支持 safe_gate/lower_bound；"
                    "请升级 flash-linear-attention>=0.5.2，"
                    "或在 optimizer.step() 之后手动 clamp A_log（见 README）。")
            gate_kwargs = dict(safe_gate=True, lower_bound=config.kda_lower_bound)

        return KimiDeltaAttention(
            hidden_size=config.dim,
            expand_v=config.kda_expand_v,
            head_dim=head_dim,
            num_heads=config.n_heads,
            mode="chunk",
            use_short_conv=config.kda_use_short_conv,
            conv_size=config.kda_conv_size,
            conv_bias=False,
            layer_idx=layer_idx,
            norm_eps=config.norm_eps,
            **gate_kwargs,
        )

    raise ValueError(
        f"Unknown attn_impl: {impl!r}. This branch ships 'delta_net' and 'kda'."
    )


class Layer(nn.Module):
    """Pre-norm residual block: mixer + gated MLP."""

    def __init__(self, layer_idx: int, config: ModelConfig):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_norm = nn.RMSNorm(config.dim, eps=config.norm_eps)
        self.post_norm = nn.RMSNorm(config.dim, eps=config.norm_eps)
        self.mixer = _build_token_mixer(config, layer_idx)
        self.mlp = GatedMLP(hidden_size=config.dim, hidden_ratio=config.expand_ratio)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Pre-norm: the mixer must see the normalised residual stream.
        # DeltaNet ignores attention masks for packed (unpadded) sequences, so
        # we never pass one during training.
        mixer_out = self.mixer(self.input_norm(hidden_states), attention_mask=None, use_cache=False)[0]
        hidden_states = hidden_states + mixer_out

        hidden_states = hidden_states + self.mlp(self.post_norm(hidden_states))
        return hidden_states


class LanguageModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.emb = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList(
            [Layer(i, config) for i in range(config.n_layers)]
        )
        self.norm = nn.RMSNorm(config.dim, eps=config.norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        use_gradient_checkpoint: bool = False,
    ) -> torch.Tensor:
        hidden_states = self.emb(input_ids)

        for layer in self.layers:
            if use_gradient_checkpoint and self.training:
                hidden_states = checkpoint(layer, hidden_states, use_reentrant=False)
            else:
                hidden_states = layer(hidden_states)

        return self.norm(hidden_states)


def chunked_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    chunk_size: int = 2048,
) -> torch.Tensor:
    """Cross-entropy without materialising the full ``[B*T, vocab]`` logits.

    ``labels`` are already shifted (``labels[:, t] == input_ids[:, t + 1]``).
    The vocabulary is 32k, so for a 0.5M-token batch the full logits tensor
    would be tens of GB; slicing over the flattened batch/time axis keeps the
    peak at ``chunk_size * vocab`` floats.
    """
    hidden = hidden_states.reshape(-1, hidden_states.size(-1))
    target = labels.reshape(-1)

    total = hidden.new_zeros((), dtype=torch.float32)
    count = torch.zeros((), dtype=torch.float32, device=hidden.device)
    for start in range(0, hidden.size(0), chunk_size):
        h = hidden[start:start + chunk_size]
        t = target[start:start + chunk_size]
        logits = F.linear(h, weight).float()
        total = total + F.cross_entropy(
            logits, t, ignore_index=ignore_index, reduction="sum"
        )
        count = count + (t != ignore_index).sum()

    return total / count.clamp(min=1.0)


class ModelForCausalLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model = LanguageModel(config)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)

    # -- helpers used by eval / lm-eval harness wrappers ---------------------
    def tie_weights(self) -> None:
        """No-op: embedding and LM head are independent matrices."""
        return

    def get_input_embeddings(self):
        return self.model.emb

    def get_output_embeddings(self):
        return self.lm_head

    def get_output_norm(self):
        return self.model.norm

    @property
    def dtype(self) -> torch.dtype:
        """HF-style convenience (lm-eval reads ``model.dtype``)."""
        try:
            return next(self.parameters()).dtype
        except StopIteration:  # pragma: no cover
            return torch.float32

    def num_parameters(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.model.emb.weight.numel() + self.lm_head.weight.numel()
        return n

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_gradient_checkpoint: bool = False,
        **kwargs,
    ) -> ModelOutput:
        """Causal-LM forward.

        ``attention_mask`` is accepted so lm-eval's ``HFLM`` can drive this
        module (it always passes one).  The backbone itself is a packed-sequence
        recurrent model with no padding mask support, so evaluation must use
        ``batch_size=1``; the argument is otherwise ignored.
        """
        hidden_states = self.model(
            input_ids, use_gradient_checkpoint=use_gradient_checkpoint
        )

        loss = None
        if labels is not None:
            loss = chunked_cross_entropy(hidden_states, self.lm_head.weight, labels)

        logits = None
        if not self.training:
            logits = self.lm_head(hidden_states)

        return ModelOutput(logits=logits, loss=loss)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_length: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
        do_sample: bool = False,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        eos_token_id=2,
        pad_token_id: Optional[int] = None,
        stopping_criteria=None,
        use_cache: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """Greedy generation, for lm-eval's ``generate_until`` tasks.

        No KV cache: every step re-runs the prefix and only the *last* position
        is projected to vocabulary (cheap), so a 48-token completion costs 48
        forwards.  Sampling is not implemented -- ``do_sample`` must be False
        (the CRIR ICR tasks all use greedy decoding).
        """
        if do_sample:
            raise NotImplementedError(
                "this model only implements greedy generate(); set do_sample=False"
            )

        if max_new_tokens is None:
            if max_length is None:
                max_new_tokens = 100
            else:
                max_new_tokens = max(0, int(max_length) - input_ids.shape[1])

        eos = eos_token_id
        eos_set = set(eos) if isinstance(eos, (list, tuple)) else {eos}
        ids = input_ids
        was_training = self.training
        self.eval()

        for _ in range(max_new_tokens):
            hidden = self.model(ids)                    # [1, T, D]
            logits = self.lm_head(hidden[:, -1, :])     # [1, V]
            nxt = logits.argmax(dim=-1, keepdim=True)   # [1, 1]
            ids = torch.cat([ids, nxt], dim=1)

            if int(nxt[0, 0].item()) in eos_set:
                break
            if stopping_criteria is not None:
                try:
                    if bool(stopping_criteria(ids, None)):
                        break
                except TypeError:
                    pass

        if was_training:
            self.train()
        return ids
