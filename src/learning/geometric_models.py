''' 
/* SHREC 2025
Marco Guerra

*/
'''

# NN models


import torch
import torch.nn as nn



class ResidualMLPBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        out = self.fc1(x)
        out = self.act(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.dropout(out)
        out = self.norm(out + residual)
        return out


class SharedBlockEncoder(nn.Module):
    """
    Encodes each block of size `b` via a small shared MLP phi.
    Input: (batch, n_blocks, b)  -> output: (batch, n_blocks, out_dim)
    """
    def __init__(self, b, hidden, out_dim, dropout=0.1):
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(b, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x_blocks):
        # x_blocks: (B, n, b)
        B, n, b = x_blocks.shape
        # flatten to (B*n, b) to run through phi
        flat = x_blocks.reshape(B * n, b)
        encoded = self.phi(flat)            # (B*n, out_dim)
        encoded = encoded.view(B, n, -1)   # (B, n, out_dim)
        return encoded


class RotationalMLP(nn.Module):
    def __init__(
        self,
        P,                  # total input dim
        num_classes,
        n_blocks,           # number of permuted blocks
        b,                  # block size
        block_hidden=64,
        block_out=32,
        mlp_hidden=128,
        mlp_depth=2,
        dropout=0.25,
    ):
        super().__init__()
        self.P = P
        self.n_blocks = n_blocks
        self.b = b
        self.K = n_blocks * b
        assert self.K <= P, "n_blocks * b must be <= P"
        self.inv_dim = P - self.K

        # shared encoder for blocks
        self.block_encoder = SharedBlockEncoder(b=b, hidden=block_hidden, out_dim=block_out, dropout=dropout)

        # after pooling we have two block pools (mean + max)
        pooled_dim = 2 * block_out

        # optionally project invariant features
        if self.inv_dim > 0:
            self.inv_proj = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(self.inv_dim, 97),
                nn.GELU(),
                nn.LayerNorm(97),
                nn.Dropout(dropout),
                nn.Linear(97, 97),
                nn.GELU(),
                nn.LayerNorm(97),
                nn.Dropout(dropout),
                nn.Linear(97, min(self.inv_dim, block_out)),
                nn.GELU(),
                nn.LayerNorm(min(self.inv_dim, block_out))
                
            )
            inv_proj_dim = min(self.inv_dim, block_out)
        else:
            self.inv_proj = None
            inv_proj_dim = 0

        # merged feature dimension
        merged_dim = pooled_dim + inv_proj_dim

        # initial linear to mlp_hidden
        self.input_proj = nn.Linear(merged_dim, mlp_hidden)
        self.input_ln = nn.LayerNorm(mlp_hidden)
        self.input_act = nn.GELU()
        self.input_dropout = nn.Dropout(dropout)

        # residual MLP stack
        self.res_blocks = nn.ModuleList([ResidualMLPBlock(mlp_hidden, dropout=dropout) for _ in range(max(1, mlp_depth))])

        # classifier head
        self.head = nn.Sequential(
            nn.LayerNorm(mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, num_classes)
        )

    def forward(self, x):
        """
        x: (batch, P)
        returns logits (batch, num_classes)
        """
        B = x.shape[0]
        # split blocks and invariant part
        if self.K > 0:
            blocks = x[:, :self.K].view(B, self.n_blocks, self.b)   # (B, n, b)
            enc = self.block_encoder(blocks)                        # (B, n, block_out)
            # pool across blocks
            mean_pool = enc.mean(dim=1)     # (B, block_out)
            max_pool, _ = enc.max(dim=1)    # (B, block_out)
            pooled = torch.cat([mean_pool, max_pool], dim=1)   # (B, 2*block_out)
        else:
            pooled = x.new_zeros((B, 0))

        if self.inv_dim > 0:
            inv = x[:, self.K:]
            inv_proj = self.inv_proj(inv)   # (B, inv_proj_dim)
            merged = torch.cat([pooled, inv_proj], dim=1)
        else:
            merged = pooled

        # project to mlp hidden
        out = self.input_proj(merged)
        out = self.input_ln(out)
        out = self.input_act(out)
        out = self.input_dropout(out)

        # residual stack
        for r in self.res_blocks:
            out = r(out)

        logits = self.head(out)
        return logits
