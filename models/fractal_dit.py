import torch
import torch.nn as nn
from utils.config import Config

class FractalBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim)
        )
        self.adaLN = nn.Linear(dim, 6 * dim)

    def forward(self, x, t_emb):
        gate = self.adaLN(t_emb).unsqueeze(1)
        sh1, sc1, g1, sh2, sc2, g2 = gate.chunk(6, dim=-1)
        
        x_n = self.norm1(x) * (1 + sc1) + sh1
        # 始终返回 attn_weights
        attn_out, attn_weights = self.attn(x_n, x_n, x_n, average_attn_weights=True)
        x = x + g1 * attn_out
        
        x_n = self.norm2(x) * (1 + sc2) + sh2
        x = x + g2 * self.mlp(x_n)
        return x, attn_weights

class FractalDiT(nn.Module):
    def __init__(self, depth=12):
        super().__init__()
        # 频率轴局部特征提取
        self.freq_conv = nn.Sequential(
            nn.Conv1d(Config.K, 64, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(64, 16, 3, padding=1),
            nn.Flatten(2)
        )
        
        # 映射到 Hidden Dim (16 * 3 * 16 取决于输入的 cat 组合)
        self.input_layer = nn.Linear(16 * 48, Config.HIDDEN_DIM)
        self.pos_embed = nn.Parameter(torch.randn(1, 64, Config.HIDDEN_DIM))
        self.t_embed = nn.Sequential(nn.Linear(Config.HIDDEN_DIM, Config.HIDDEN_DIM), nn.SiLU())
        
        self.blocks = nn.ModuleList([FractalBlock(Config.HIDDEN_DIM, 8) for _ in range(depth)])
        
        self.recon_head = nn.Linear(Config.HIDDEN_DIM, Config.K * 2 * 16)
        self.score_head = nn.Sequential(
            nn.Linear(Config.HIDDEN_DIM, Config.HIDDEN_DIM),
            nn.SiLU(),
            nn.Linear(Config.HIDDEN_DIM, 16)
        )

    def forward(self, Y, M, return_attn=True):
        B = Y.shape[0]
        # Y: [B, 64, 128, 2, 4, 4]
        # M: [B, 64, 1, 4, 4]
        M_ext = M.unsqueeze(2).expand(-1, -1, Config.K, -1, -1, -1)
        inp = torch.cat([Y, M_ext], dim=3).view(-1, Config.K, 48)
        
        h = self.freq_conv(inp).view(B, 64, -1)
        h = self.input_layer(h) + self.pos_embed
        
        # 零时间嵌入
        t_emb = self.t_embed(torch.zeros(B, Config.HIDDEN_DIM, device=Y.device))
        
        layer_attns = []
        for block in self.blocks:
            h, attn = block(h, t_emb)
            if return_attn:
                layer_attns.append(attn)
            
        x_0 = self.recon_head(h).view(B, 64, Config.K, 2, 4, 4)
        score = torch.sigmoid(self.score_head(h)).view(B, 64, 1, 4, 4)
        
        # --- 重点：始终返回 3 个值 ---
        attn_out = torch.stack(layer_attns) if return_attn else None
        return x_0, score, attn_out
