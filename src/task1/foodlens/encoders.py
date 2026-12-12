"""视觉编码器：图像 -> memory [B, N, dim]。

契约（与 decoders.py 对齐）：
- forward(x: [B,3,224,224]) -> [B, N, dim]，N 由实现决定，调用方不得假设；
- **位置信息由编码器自己负责加**：ResNet 的 49 个网格位置无序，需可学习位置编码；
  ViT 的 197 个 token 已在 encoder 内部含 patch+pos 编码，不能重复加。
"""
import torch
from torch import nn
from torchvision import models
from functools import partial

_VIT_WEIGHTS = {
    "vit_b_16": models.ViT_B_16_Weights,
    "vit_l_16": models.ViT_L_16_Weights,
}
_VIT_BUILDERS = {
    "vit_b_16": models.vit_b_16,
    "vit_l_16": models.vit_l_16,
}


def _needs_grad(module):
    return torch.is_grad_enabled() and any(p.requires_grad for p in module.parameters())


class ResNetGridEncoder(nn.Module):
    """ResNet18 网格特征 + 可学习位置编码。输出 [B,49,dim]。"""

    name = "resnet18"
    n_tokens = 49

    def __init__(self, dim=256, pretrained=False, use_pos=True):
        super().__init__()
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.cnn = nn.Sequential(*list(net.children())[:-2])   # 去掉 avgpool 与 fc
        for p in self.cnn.parameters():
            p.requires_grad = False
        self.proj = nn.Linear(512, dim)
        # 旧实现里叫 visual_pos，迁移函数负责改名。
        # 平均池化类解码器（GRU）会把序列压成一个向量，顺序信息本就丢失，故不加位置编码。
        self.pos = nn.Parameter(torch.randn(1, self.n_tokens, dim) * .02) if use_pos else None

    def forward(self, x):
        self.cnn.eval()                                        # BN 永远不更新
        with torch.set_grad_enabled(_needs_grad(self.cnn)):
            f = self.cnn(x).flatten(2).transpose(1, 2)         # [B,49,512]
        f = self.proj(f)
        return f if self.pos is None else f + self.pos         # [B,49,dim]

    def configure_finetuning(self, blocks=0):
        if blocks not in (0, 1, 2):
            raise ValueError('blocks must be 0, 1, or 2')
        for p in self.cnn.parameters():
            p.requires_grad = False
        for block in list(self.cnn.children())[-blocks:] if blocks else []:
            for p in block.parameters():
                p.requires_grad = True


class ViTPatchEncoder(nn.Module):
    """torchvision ViT（B/16 或 L/16）patch token（含 CLS）。输出 [B,197,dim]，不再加位置编码。

    arch="vit_b_16"（768 维）或 "vit_l_16"（1024 维）；两者 token 数都是 197（224/16）。
    """

    name = "vit_b16"
    n_tokens = 197

    def __init__(self, dim=256, pretrained=True, arch="vit_b_16"):
        super().__init__()
        if arch not in _VIT_BUILDERS:
            raise ValueError(f"unsupported torchvision ViT: {arch}")
        weights = _VIT_WEIGHTS[arch].IMAGENET1K_V1 if pretrained else None
        self.vit = _VIT_BUILDERS[arch](weights=weights)
        for p in self.vit.parameters():
            p.requires_grad = False
        self.hidden_dim = self.vit.hidden_dim
        self.proj = nn.Linear(self.hidden_dim, dim)
        self.name = arch.replace("_", "")          # vitb16 / vitl16

    def forward(self, x):
        self.vit.eval()
        with torch.set_grad_enabled(_needs_grad(self.vit)):
            t = self.vit._process_input(x)                      # [B,196,H] patch token
            cls = self.vit.class_token.expand(t.size(0), -1, -1)
            t = self.vit.encoder(torch.cat([cls, t], dim=1))     # [B,197,H]，已含位置
        return self.proj(t)                                    # [B,197,dim]

    def configure_finetuning(self, blocks=0):
        if blocks not in (0, 1, 2):
            raise ValueError('blocks must be 0, 1, or 2')
        for p in self.vit.parameters():
            p.requires_grad = False
        for block in list(self.vit.encoder.layers)[-blocks:] if blocks else []:
            for p in block.parameters():
                p.requires_grad = True


class TimmViTEncoder(nn.Module):
    """任意 timm ViT（DINOv2 / SigLIP / EVA 等）。输出 [B,N,dim]，位置编码由模型内部负责。

    用法示例 arch="vit_large_patch14_dinov2.lvd142m"（DINOv2-L，patch14，224 输入 → 257 token）。
    需要 `pip install timm`。
    """

    name = "timm_vit"
    n_tokens = None                                  # 随 arch / 输入尺寸变化

    def __init__(self, dim=256, pretrained=True, arch="vit_large_patch14_dinov2.lvd142m"):
        super().__init__()
        try:
            import timm
        except ImportError as e:
            raise ImportError('TimmViTEncoder 需要 timm：pip install timm') from e
        self.vit = timm.create_model(arch, pretrained=pretrained, num_classes=0,
                                     dynamic_img_size=True)
        for p in self.vit.parameters():
            p.requires_grad = False
        self.hidden_dim = self.vit.embed_dim
        self.proj = nn.Linear(self.hidden_dim, dim)
        self.name = arch.split(".")[0]

    def forward(self, x):
        self.vit.eval()
        with torch.set_grad_enabled(_needs_grad(self.vit)):
            t = self.vit.forward_features(x)                     # [B,N,H]（含 CLS/GAP token，模型自带位置）
        return self.proj(t)

    def configure_finetuning(self, blocks=0):
        if blocks not in (0, 1, 2):
            raise ValueError('blocks must be 0, 1, or 2')
        for p in self.vit.parameters():
            p.requires_grad = False
        for block in list(self.vit.blocks)[-blocks:] if blocks else []:
            for p in block.parameters():
                p.requires_grad = True


ENCODERS = {
    "resnet18": ResNetGridEncoder,
    "vit_b16": partial(ViTPatchEncoder, arch="vit_b_16"),
    "vit_l16": partial(ViTPatchEncoder, arch="vit_l_16"),
    # 更大的 timm 主干（服务器上先 pip install timm）
    "vit_l14_dino": partial(TimmViTEncoder, arch="vit_large_patch14_dinov2.lvd142m"),
    "vit_so400m_siglip": partial(TimmViTEncoder, arch="vit_so400m_patch14_siglip_224"),
}
