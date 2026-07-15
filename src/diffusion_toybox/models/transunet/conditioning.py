from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CONDITION_SLOTS = 4
FULL_IMAGE_TASK_ID = 0
MOSAIC_2X2_TASK_ID = 1
NUM_CONDITION_TASKS = 2
PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
BYTE_TOKEN_OFFSET = 3
BYTE_VOCAB_SIZE = BYTE_TOKEN_OFFSET + 256

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_prompt_text(value: str) -> str:
    normalized = value.replace("_", " ").casefold().strip()
    return _WHITESPACE_RE.sub(" ", normalized)


def metadata_to_prompt(metadata: Mapping[str, Any]) -> str:
    palette = metadata.get("palette")
    palette_name = palette.get("name") if isinstance(palette, Mapping) else None
    fields = {
        "leaf_style": metadata.get("leaf_style"),
        "leaf_category": metadata.get("leaf_category"),
        "palette.name": palette_name,
    }
    missing = [name for name, value in fields.items() if not isinstance(value, str) or not value.strip()]
    if missing:
        raise ValueError(f"Metadata is missing required prompt fields: {', '.join(missing)}.")
    style = normalize_prompt_text(str(fields["leaf_style"]))
    category = normalize_prompt_text(str(fields["leaf_category"]))
    palette_value = normalize_prompt_text(str(fields["palette.name"]))
    return f"style: {style}; category: {category}; palette: {palette_value}"


class BytePromptTokenizer:
    def __init__(self, max_length: int = 96):
        if max_length < 4:
            raise ValueError("max_length must be at least 4.")
        self.max_length = int(max_length)

    @property
    def max_payload_bytes(self) -> int:
        return self.max_length - 2

    def encode_prompt(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = normalize_prompt_text(prompt)
        if not normalized:
            raise ValueError("Prompt must not be empty.")
        payload = normalized.encode("utf-8")
        if len(payload) > self.max_payload_bytes:
            raise ValueError(
                f"Prompt is {len(payload)} UTF-8 bytes; maximum is {self.max_payload_bytes}."
            )

        token_ids = torch.full((self.max_length,), PAD_TOKEN_ID, dtype=torch.long)
        token_mask = torch.zeros((self.max_length,), dtype=torch.bool)
        encoded = [BOS_TOKEN_ID, *(byte + BYTE_TOKEN_OFFSET for byte in payload), EOS_TOKEN_ID]
        length = len(encoded)
        token_ids[:length] = torch.tensor(encoded, dtype=torch.long)
        token_mask[:length] = True
        return token_ids, token_mask

    def encode_prompts(self, prompts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        if len(prompts) != NUM_CONDITION_SLOTS:
            raise ValueError(f"Exactly {NUM_CONDITION_SLOTS} prompts are required.")
        encoded = [self.encode_prompt(prompt) for prompt in prompts]
        token_ids = torch.stack([item[0] for item in encoded], dim=0)
        token_mask = torch.stack([item[1] for item in encoded], dim=0)
        return token_ids, token_mask

    def encode_full_prompt(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        token_ids = torch.full(
            (NUM_CONDITION_SLOTS, self.max_length),
            PAD_TOKEN_ID,
            dtype=torch.long,
        )
        token_mask = torch.zeros_like(token_ids, dtype=torch.bool)
        prompt_ids, prompt_mask = self.encode_prompt(prompt)
        token_ids[0] = prompt_ids
        token_mask[0] = prompt_mask
        return token_ids, token_mask


class BiasFreeRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1.0e-6):
        super().__init__()
        self.eps = float(eps)
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return normalized * self.scale


class BiasFreeSequenceAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads.")
        self.num_heads = int(num_heads)
        self.head_dim = dim // num_heads
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        self.q_norm = BiasFreeRMSNorm(self.head_dim)
        self.k_norm = BiasFreeRMSNorm(self.head_dim)

    def forward(self, x: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q = q.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        attention_mask = token_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        out = out.transpose(1, 2).reshape(batch, length, dim)
        return self.to_out(out)


class BiasFreeSwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.to_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.to_value = nn.Linear(dim, hidden_dim, bias=False)
        self.to_out = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_out(F.silu(self.to_gate(x)) * self.to_value(x))


class BiasFreeSequenceBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_mult: float):
        super().__init__()
        hidden_dim = max(1, int(dim * ffn_mult))
        self.attn_norm = BiasFreeRMSNorm(dim)
        self.attn = BiasFreeSequenceAttention(dim, num_heads)
        self.attn_scale = nn.Parameter(torch.full((dim,), 1.0e-2))
        self.ffn_norm = BiasFreeRMSNorm(dim)
        self.ffn = BiasFreeSwiGLU(dim, hidden_dim)
        self.ffn_scale = nn.Parameter(torch.full((dim,), 1.0e-2))

    def forward(self, x: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), token_mask) * self.attn_scale.view(1, 1, -1)
        return x + self.ffn(self.ffn_norm(x)) * self.ffn_scale.view(1, 1, -1)


class TextConditionEncoder(nn.Module):
    def __init__(
        self,
        *,
        max_length: int,
        dim: int,
        num_layers: int,
        num_heads: int,
        ffn_mult: float,
    ):
        super().__init__()
        self.max_length = int(max_length)
        self.dim = int(dim)
        self.token_embedding = nn.Embedding(BYTE_VOCAB_SIZE, dim, padding_idx=PAD_TOKEN_ID)
        self.position_embedding = nn.Parameter(torch.empty(max_length, dim))
        self.prompt_blocks = nn.ModuleList(
            [BiasFreeSequenceBlock(dim, num_heads, ffn_mult) for _ in range(num_layers)]
        )
        self.prompt_norm = BiasFreeRMSNorm(dim)
        self.null_prompt = nn.Parameter(torch.empty(dim))
        self.slot_embedding = nn.Parameter(torch.empty(NUM_CONDITION_SLOTS, dim))
        self.global_token = nn.Parameter(torch.empty(1, 1, dim))
        self.task_embedding = nn.Embedding(NUM_CONDITION_TASKS, dim)
        self.slot_mixer = BiasFreeSequenceBlock(dim, num_heads, ffn_mult)
        self.context_norm = BiasFreeRMSNorm(dim)
        self._init_parameters()

    def _init_parameters(self) -> None:
        nn.init.normal_(self.position_embedding, std=0.02)
        nn.init.normal_(self.null_prompt, std=0.02)
        nn.init.normal_(self.slot_embedding, std=0.02)
        nn.init.normal_(self.global_token, std=0.02)
        nn.init.normal_(self.task_embedding.weight, std=0.02)

    def forward(
        self,
        token_ids: torch.Tensor,
        token_mask: torch.Tensor,
        task_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if token_ids.ndim != 3 or token_mask.shape != token_ids.shape:
            raise ValueError("token_ids and token_mask must have shape [B, 4, L].")
        batch, slots, length = token_ids.shape
        if slots != NUM_CONDITION_SLOTS:
            raise ValueError(f"Expected {NUM_CONDITION_SLOTS} condition slots, got {slots}.")
        if length != self.max_length:
            raise ValueError(f"Expected token length {self.max_length}, got {length}.")
        if task_ids.shape != (batch,):
            raise ValueError(f"task_ids must have shape [B], got {tuple(task_ids.shape)}.")

        token_ids = token_ids.to(dtype=torch.long)
        token_mask = token_mask.to(dtype=torch.bool)
        task_ids = task_ids.to(device=token_ids.device, dtype=torch.long)
        flat_ids = token_ids.reshape(batch * slots, length)
        flat_mask = token_mask.reshape(batch * slots, length)
        prompt_present = flat_mask.any(dim=1)
        safe_mask = flat_mask.clone()
        safe_mask[~prompt_present, 0] = True

        x = self.token_embedding(flat_ids) + self.position_embedding.unsqueeze(0)
        for block in self.prompt_blocks:
            x = block(x, safe_mask)
        x = self.prompt_norm(x)
        weights = flat_mask.to(dtype=x.dtype).unsqueeze(-1)
        pooled = (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        pooled = torch.where(prompt_present.unsqueeze(-1), pooled, self.null_prompt.unsqueeze(0))
        slots_context = pooled.reshape(batch, slots, self.dim) + self.slot_embedding.unsqueeze(0)

        global_context = self.global_token.expand(batch, -1, -1)
        global_context = global_context + self.task_embedding(task_ids).unsqueeze(1)
        context = torch.cat((global_context, slots_context), dim=1)
        context_mask = torch.cat(
            (
                torch.ones((batch, 1), device=context.device, dtype=torch.bool),
                prompt_present.reshape(batch, slots),
            ),
            dim=1,
        )
        context = self.slot_mixer(context, context_mask)
        context = self.context_norm(context)
        return context, context_mask


class TextCrossAttention(nn.Module):
    def __init__(self, query_dim: int, context_dim: int, num_heads: int):
        super().__init__()
        if query_dim % num_heads != 0:
            raise ValueError("query_dim must be divisible by num_heads.")
        self.num_heads = int(num_heads)
        self.head_dim = query_dim // num_heads
        inner_dim = self.num_heads * self.head_dim
        self.query_norm = BiasFreeRMSNorm(query_dim)
        self.context_norm = BiasFreeRMSNorm(context_dim)
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, query_dim, bias=False)
        self.q_norm = BiasFreeRMSNorm(self.head_dim)
        self.k_norm = BiasFreeRMSNorm(self.head_dim)

    @staticmethod
    def _slot_attention_mask(height: int, width: int, device: torch.device) -> torch.Tensor:
        if height % 2 != 0 or width % 2 != 0:
            raise ValueError("Quadrant-conditioned cross attention requires even height and width.")
        rows = torch.arange(height, device=device).view(height, 1)
        cols = torch.arange(width, device=device).view(1, width)
        slot_ids = (rows >= height // 2).long() * 2 + (cols >= width // 2).long()
        slot_ids = slot_ids.reshape(-1)
        mask = torch.zeros(
            (height * width, NUM_CONDITION_SLOTS + 1),
            device=device,
            dtype=torch.bool,
        )
        mask[:, 0] = True
        mask[torch.arange(height * width, device=device), slot_ids + 1] = True
        return mask

    @staticmethod
    def _task_attention_mask(
        height: int,
        width: int,
        task_ids: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        mosaic_mask = TextCrossAttention._slot_attention_mask(height, width, device)
        full_mask = torch.zeros_like(mosaic_mask)
        full_mask[:, :2] = True
        task_ids = task_ids.to(device=device, dtype=torch.long)
        return torch.where(
            (task_ids == FULL_IMAGE_TASK_ID).view(-1, 1, 1),
            full_mask.unsqueeze(0),
            mosaic_mask.unsqueeze(0),
        )

    def forward(
        self,
        query: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        task_ids: torch.Tensor,
        *,
        height: int,
        width: int,
    ) -> torch.Tensor:
        batch, query_length, query_dim = query.shape
        if query_length != height * width:
            raise ValueError("Text cross-attention query length does not match height*width.")
        if context.shape[0] != batch or context.shape[1] != NUM_CONDITION_SLOTS + 1:
            raise ValueError("Text context must have shape [B, 5, D].")
        if context_mask.shape != context.shape[:2]:
            raise ValueError("Text context mask must have shape [B, 5].")
        if task_ids.shape != (batch,):
            raise ValueError("task_ids must have shape [B].")

        normalized_query = self.query_norm(query)
        normalized_context = self.context_norm(context)
        q = self.to_q(normalized_query)
        k = self.to_k(normalized_context)
        v = self.to_v(normalized_context)
        context_length = context.shape[1]
        q = q.view(batch, query_length, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, context_length, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, context_length, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        route_mask = self._task_attention_mask(height, width, task_ids, query.device)
        attention_mask = route_mask & context_mask.to(device=query.device, dtype=torch.bool).unsqueeze(1)
        attention_mask = attention_mask.unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        out = out.transpose(1, 2).reshape(batch, query_length, query_dim)
        return self.to_out(out)
