"""ViT-5 backbone implementation (arXiv:2602.08071).

Modernizes the plain Vision Transformer with:
- Bias-free RMSNorm everywhere (pre-norm, final norm, and QK-Norm).
- Bias-free QKV projections with RMSNorm QK-Normalization.
- LayerScale on attention and MLP residual branches.
- Standard GELU MLP (avoiding SwiGLU over-gating with LayerScale).
- Hybrid positional encoding: bicubic-interpolated learnable APE + cached 2D axial RoPE.
- Learnable register tokens with a separate higher-frequency 2D RoPE (theta=100 vs 10000).
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    """Bias-free Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        """Initialize RMSNorm.

        Args:
            dim (int): Feature dimension to normalize.
            eps (float, optional): Small constant for numerical stability. Defaults to 1e-6.
        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMS normalization along the last dimension.

        Args:
            x (torch.Tensor): Input tensor of shape `(..., dim)`.

        Returns:
            torch.Tensor: Normalized tensor with the same shape and dtype as `x`.
        """
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the last dimension pairs for RoPE application."""
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to query or key tensor."""
    return (x * cos) + (_rotate_half(x) * sin)


def _build_2d_rope_freqs(
    grid_h: int,
    grid_w: int,
    head_dim: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 2D axial RoPE `(cos, sin)` tables for a `(grid_h, grid_w)` grid.

    Args:
        grid_h (int): Grid height in tokens.
        grid_w (int): Grid width in tokens.
        head_dim (int): Attention head dimension (must be divisible by 4).
        theta (float): RoPE frequency base (smaller values yield higher frequencies).
        device (torch.device): Target device.
        dtype (torch.dtype): Target floating-point dtype.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: `(cos, sin)` tensors of shape
            `(grid_h * grid_w, head_dim)`.
    """
    if head_dim % 4 != 0:
        raise ValueError(f"head_dim must be divisible by 4 for 2D RoPE, got {head_dim}")

    axis_dim = head_dim // 2
    inv_freq = 1.0 / (
        theta
        ** (torch.arange(0, axis_dim, 2, device=device, dtype=torch.float32) / axis_dim)
    )

    ys = torch.arange(grid_h, device=device, dtype=torch.float32)
    xs = torch.arange(grid_w, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    freqs_y = torch.outer(grid_y.flatten(), inv_freq)
    freqs_x = torch.outer(grid_x.flatten(), inv_freq)
    freqs = torch.cat((freqs_y, freqs_x), dim=-1)
    freqs = freqs.repeat_interleave(2, dim=-1)

    return freqs.cos().to(dtype), freqs.sin().to(dtype)


class ViT5Attention(nn.Module):
    """Multi-head self-attention with bias-free QKV, RMSNorm QK-Norm, and 2D RoPE."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        """Initialize ViT-5 attention.

        Args:
            dim (int): Embedding dimension.
            num_heads (int): Number of attention heads.
            attn_drop (float, optional): Attention dropout rate. Defaults to 0.0.
            proj_drop (float, optional): Output projection dropout rate. Defaults to 0.0.
        """
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(
                f"dim ({dim}) must be divisible by num_heads ({num_heads})"
            )
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim, bias=False)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor
    ) -> torch.Tensor:
        """Compute self-attention with QK-Norm and 2D RoPE.

        Args:
            x (torch.Tensor): Input token tensor of shape `(batch_size, seq_len, dim)`.
            rope_cos (torch.Tensor): Cosine table of shape `(1, 1, seq_len, head_dim)`.
            rope_sin (torch.Tensor): Sine table of shape `(1, 1, seq_len, head_dim)`.

        Returns:
            torch.Tensor: Attention output of shape `(batch_size, seq_len, dim)`.
        """
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        q = _apply_rope(self.q_norm(q), rope_cos, rope_sin)
        k = _apply_rope(self.k_norm(k), rope_cos, rope_sin)

        drop_p = self.attn_drop if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out))


class ViT5MLP(nn.Module):
    """Standard two-layer GELU MLP (no SwiGLU to avoid over-gating with LayerScale)."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0, drop: float = 0.0) -> None:
        """Initialize the MLP block.

        Args:
            dim (int): Input and output embedding dimension.
            mlp_ratio (float, optional): Hidden dimension expansion ratio. Defaults to 4.0.
            drop (float, optional): Dropout rate. Defaults to 0.0.
        """
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the GELU feed-forward network.

        Args:
            x (torch.Tensor): Input tensor of shape `(batch_size, seq_len, dim)`.

        Returns:
            torch.Tensor: Output tensor of shape `(batch_size, seq_len, dim)`.
        """
        x = self.drop1(self.act(self.fc1(x)))
        return self.drop2(self.fc2(x))


class ViT5Block(nn.Module):
    """Transformer block with RMSNorm, ViT-5 attention, LayerScale, and GELU MLP."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        init_values: float = 1e-4,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        """Initialize a ViT-5 transformer block.

        Args:
            dim (int): Embedding dimension.
            num_heads (int): Number of attention heads.
            mlp_ratio (float, optional): MLP hidden expansion ratio. Defaults to 4.0.
            init_values (float, optional): Initial value for LayerScale parameters. Defaults to 1e-4.
            attn_drop (float, optional): Attention dropout rate. Defaults to 0.0.
            proj_drop (float, optional): Projection/MLP dropout rate. Defaults to 0.0.
        """
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = ViT5Attention(
            dim, num_heads, attn_drop=attn_drop, proj_drop=proj_drop
        )
        self.gamma1 = nn.Parameter(init_values * torch.ones(dim))

        self.norm2 = RMSNorm(dim)
        self.mlp = ViT5MLP(dim, mlp_ratio=mlp_ratio, drop=proj_drop)
        self.gamma2 = nn.Parameter(init_values * torch.ones(dim))

    def forward(
        self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor
    ) -> torch.Tensor:
        """Run one ViT-5 transformer block.

        Args:
            x (torch.Tensor): Input token tensor of shape `(batch_size, seq_len, dim)`.
            rope_cos (torch.Tensor): Cosine table of shape `(1, 1, seq_len, head_dim)`.
            rope_sin (torch.Tensor): Sine table of shape `(1, 1, seq_len, head_dim)`.

        Returns:
            torch.Tensor: Updated token tensor of shape `(batch_size, seq_len, dim)`.
        """
        x = x + self.gamma1 * self.attn(self.norm1(x), rope_cos, rope_sin)
        x = x + self.gamma2 * self.mlp(self.norm2(x))
        return x


class ViT5(nn.Module):
    """ViT-5 vision backbone returning the normalized `[CLS]` token representation."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        num_reg_tokens: int = 4,
        patch_rope_theta: float = 10000.0,
        reg_rope_theta: float = 100.0,
        init_values: float = 1e-4,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        """Initialize the ViT-5 backbone.

        Args:
            img_size (int, optional): Base square image size for initial APE grid. Defaults to 224.
            patch_size (int, optional): Square patch size. Defaults to 16.
            in_chans (int, optional): Number of input image channels. Defaults to 3.
            embed_dim (int, optional): Token embedding dimension. Defaults to 384.
            depth (int, optional): Number of transformer blocks. Defaults to 12.
            num_heads (int, optional): Number of attention heads. Defaults to 6.
            mlp_ratio (float, optional): MLP expansion ratio. Defaults to 4.0.
            num_reg_tokens (int, optional): Number of learnable register tokens. Defaults to 4.
            patch_rope_theta (float, optional): 2D RoPE base frequency for patch tokens. Defaults to 10000.0.
            reg_rope_theta (float, optional): 2D RoPE base frequency for register tokens. Defaults to 100.0.
            init_values (float, optional): Initial LayerScale value. Defaults to 1e-4.
            attn_drop (float, optional): Attention dropout rate. Defaults to 0.0.
            proj_drop (float, optional): Projection/MLP dropout rate. Defaults to 0.0.
        """
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_features = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.num_reg_tokens = num_reg_tokens
        self.patch_rope_theta = patch_rope_theta
        self.reg_rope_theta = reg_rope_theta

        self.base_grid_h = img_size // patch_size
        self.base_grid_w = img_size // patch_size
        num_patches = self.base_grid_h * self.base_grid_w

        self.patch_embed = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.reg_token = (
            nn.Parameter(torch.zeros(1, num_reg_tokens, embed_dim))
            if num_reg_tokens > 0
            else None
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))

        self.blocks = nn.ModuleList(
            [
                ViT5Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    init_values=init_values,
                    attn_drop=attn_drop,
                    proj_drop=proj_drop,
                )
                for _ in range(depth)
            ]
        )
        self.norm = RMSNorm(embed_dim)

        self._rope_cache: dict[
            tuple[int, int, torch.device, torch.dtype],
            tuple[torch.Tensor, torch.Tensor],
        ] = {}

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        if self.reg_token is not None:
            nn.init.trunc_normal_(self.reg_token, std=0.02)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _get_pos_embed(self, grid_h: int, grid_w: int) -> torch.Tensor:
        """Return APE interpolated to `(grid_h, grid_w)` when needed."""
        if grid_h == self.base_grid_h and grid_w == self.base_grid_w:
            return self.pos_embed
        pos = self.pos_embed.reshape(
            1, self.base_grid_h, self.base_grid_w, self.embed_dim
        ).permute(0, 3, 1, 2)
        pos = F.interpolate(
            pos.float(),
            size=(grid_h, grid_w),
            mode="bicubic",
            align_corners=False,
        ).to(self.pos_embed.dtype)
        return pos.permute(0, 2, 3, 1).reshape(1, grid_h * grid_w, self.embed_dim)

    def _get_rope_tables(
        self,
        grid_h: int,
        grid_w: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cached RoPE `(cos, sin)` tables for `[CLS]`, registers, and patches."""
        key = (grid_h, grid_w, device, dtype)
        if key in self._rope_cache:
            return self._rope_cache[key]

        cos_parts = [torch.ones(1, self.head_dim, device=device, dtype=dtype)]
        sin_parts = [torch.zeros(1, self.head_dim, device=device, dtype=dtype)]

        if self.num_reg_tokens > 0:
            reg_h = math.isqrt(self.num_reg_tokens)
            if reg_h * reg_h == self.num_reg_tokens:
                reg_w = reg_h
            else:
                reg_h, reg_w = 1, self.num_reg_tokens
            reg_cos, reg_sin = _build_2d_rope_freqs(
                reg_h, reg_w, self.head_dim, self.reg_rope_theta, device, dtype
            )
            cos_parts.append(reg_cos)
            sin_parts.append(reg_sin)

        patch_cos, patch_sin = _build_2d_rope_freqs(
            grid_h, grid_w, self.head_dim, self.patch_rope_theta, device, dtype
        )
        cos_parts.append(patch_cos)
        sin_parts.append(patch_sin)

        cos = torch.cat(cos_parts, dim=0).unsqueeze(0).unsqueeze(0)
        sin = torch.cat(sin_parts, dim=0).unsqueeze(0).unsqueeze(0)
        self._rope_cache[key] = (cos, sin)
        return cos, sin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input images and return the normalized `[CLS]` token embedding.

        Args:
            x (torch.Tensor): Input image batch of shape `(batch_size, in_chans, height, width)`.

        Returns:
            torch.Tensor: `[CLS]` feature tensor of shape `(batch_size, embed_dim)`.
        """
        patches = self.patch_embed(x)
        grid_h, grid_w = patches.shape[-2], patches.shape[-1]
        tokens = patches.flatten(2).transpose(1, 2)
        tokens = tokens + self._get_pos_embed(grid_h, grid_w)

        b = tokens.shape[0]
        prefix = [self.cls_token.expand(b, -1, -1)]
        if self.reg_token is not None:
            prefix.append(self.reg_token.expand(b, -1, -1))
        x_tokens = torch.cat((*prefix, tokens), dim=1)

        rope_cos, rope_sin = self._get_rope_tables(
            grid_h, grid_w, x_tokens.device, x_tokens.dtype
        )
        for blk in self.blocks:
            x_tokens = blk(x_tokens, rope_cos, rope_sin)

        return self.norm(x_tokens)[:, 0]
