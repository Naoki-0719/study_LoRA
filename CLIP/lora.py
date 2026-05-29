import torch
import torch.nn as nn
import torch.nn.functional as F

class LoRA(nn.Module):
    def __init__(self, original_weight, rank, alpha):
        super(LoRA, self).__init__()
        self.alpha = alpha
        self.rank = rank
        self.original_weight = original_weight
        self.A = nn.Parameter(torch.random(original_weight.size(0), rank))
        self.B = nn.Parameter(torch.random(rank, original_weight.size(1)))
    
    def forward(self):
        # part of delta_W
        low_rank_modiffication = self.A @ self.B

        # Scaling the correction effect by alpha
        modified_weight = self.original_weight + self.alpha * low_rank_modiffication

        print(1+2)
        return modified_weight
    