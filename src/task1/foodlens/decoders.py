"""文本解码器：memory [B,N,dim] + 前缀 y [B,T] -> logits [B,T,V]。

契约（与 encoders.py 对齐）：
- 只依赖 memory 的 [B,N,dim] 形状，对 N 不做任何假设；
- 必须因果（GRU 天然因果；Transformer 内部建因果掩码），供逐词生成复用。
"""
import torch
from torch import nn


class GRUDecoder(nn.Module):
    """整体表示 + GRU：memory 在序列维平均后作为初始隐藏状态。"""

    name = "gru"

    def __init__(self, vocab, dim=256):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim, padding_idx=0)
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.out = nn.Linear(dim, vocab)

    def forward(self, memory, y):
        h0 = memory.mean(1).unsqueeze(0)                       # [1,B,dim]，与 N 无关
        z, _ = self.gru(self.emb(y), h0)
        return self.out(z)


class TransformerRefiner(nn.Module):
    """在解码前对 memory 再做一次自注意力（原实现的「视觉/文本编码器」那一层）。"""

    def __init__(self, dim=256, n_layers=2, n_heads=8):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.TransformerEncoderLayer(dim, n_heads, 1024, .1, batch_first=True)
             for _ in range(n_layers)])

    def forward(self, memory):
        for layer in self.layers:
            memory = layer(memory)
        return memory


class TransformerDecoder(nn.Module):
    """网格 token + Transformer 解码器：交叉注意力读 memory。"""

    name = "transformer"

    def __init__(self, vocab, dim=256, n_layers=2, n_heads=8, max_len=65):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim, padding_idx=0)
        self.pos = nn.Embedding(max_len, dim)
        self.layers = nn.ModuleList(
            [nn.TransformerDecoderLayer(dim, n_heads, 1024, .1, batch_first=True)
             for _ in range(n_layers)])
        self.out = nn.Linear(dim, vocab)

    def forward(self, memory, y):
        n = y.size(1)
        z = self.emb(y) + self.pos(torch.arange(n, device=y.device))[None]
        causal = torch.ones(n, n, device=y.device, dtype=torch.bool).triu(1)
        pad = y.eq(0)
        for layer in self.layers:
            z = layer(z, memory, tgt_mask=causal, tgt_key_padding_mask=pad)
        return self.out(z)


DECODERS = {"gru": GRUDecoder, "transformer": TransformerDecoder}
