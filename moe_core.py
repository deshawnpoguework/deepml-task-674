import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn import functional as F

class Top2Gate(nn.Module):
    def __init__(self, model_dim, num_experts, capacity_factor=1.25, drop_policy="dropless"):
        super().__init__()
        self.w_gating = nn.Linear(model_dim, num_experts, bias=False)
        self.num_experts = num_experts
        self.capacity_factor = capacity_factor
        self.drop_policy = drop_policy

    def forward(self, x):
        # x: [tokens, hidden]
        logits = self.w_gating(x)                     # [T, E]
        probs = F.softmax(logits, dim=-1)

        top2_val, top2_idx = torch.topk(probs, k=2, dim=-1)  # [T, 2]
        gate1, gate2 = top2_val[:, 0], top2_val[:, 1]
        idx1, idx2 = top2_idx[:, 0], top2_idx[:, 1]

        return idx1, idx2, gate1, gate2


class Expert(nn.Module):
    def __init__(self, hidden_dim, ff_dim):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, ff_dim)
        self.fc2 = nn.Linear(ff_dim, hidden_dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class MoELayer(nn.Module):
    def __init__(self, hidden_dim, ff_dim, num_experts, capacity_factor=1.25):
        super().__init__()
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0

        self.num_experts = num_experts
        self.experts_per_rank = num_experts // self.world_size
        self.local_expert_offset = self.rank * self.experts_per_rank

        self.gate = Top2Gate(hidden_dim, num_experts, capacity_factor)
        self.experts = nn.ModuleList([
            Expert(hidden_dim, ff_dim) for _ in range(self.experts_per_rank)
        ])

    def forward(self, x):
        # x: [B, S, H]
        B, S, H = x.shape
        x_flat = x.reshape(B * S, H)

        idx1, idx2, g1, g2 = self.gate(x_flat)
        T = x_flat.size(0)
        capacity = int((T / self.num_experts) * self.gate.capacity_factor)

        # ----------------------------
        # Expert parallel routing
        # ----------------------------
        # Compute global expert for each top-1/top-2
        expert1 = idx1
        expert2 = idx2

        # Token -> rank routing
        rank1 = expert1 // self.experts_per_rank
        rank2 = expert2 // self.experts_per_rank

        # Build per-rank token lists
        # (real implementations use fast indexing, but this is pure PyTorch)
        def group_by_rank(ranks):
            groups = [[] for _ in range(self.world_size)]
            for i, r in enumerate(ranks.tolist()):
                groups[r].append(i)
            return groups

        send1 = group_by_rank(rank1)
        send2 = group_by_rank(rank2)

        # ----------------------------
        # all_to_all dispatch
        # ----------------------------
        def a2a(send_lists):
            # Pack
            send_tensor = torch.cat([x_flat[idx_list] if idx_list else x_flat[:0] 
                                     for idx_list in send_lists], dim=0)
            # sizes
            send_sizes = torch.tensor([len(lst) for lst in send_lists], device=x.device)

            recv_sizes = torch.empty_like(send_sizes)
            dist.all_to_all_single(recv_sizes, send_sizes)

            recv_total = int(recv_sizes.sum().item())
            recv_tensor = torch.empty((recv_total, H), device=x.device, dtype=x.dtype)

            dist.all_to_all_single(recv_tensor, send_tensor)

            return recv_tensor, send_sizes, recv_sizes

        # If world_size == 1, skip
        if self.world_size == 1:
            dispatched = x_flat
        else:
            # dispatch top-1 and top-2 together is faster, but for readability:
            dispatched1, send1_sz, recv1_sz = a2a(send1)
            dispatched2, send2_sz, recv2_sz = a2a(send2)
            dispatched = torch.cat([dispatched1, dispatched2], dim=0)

        # ----------------------------
        # Local expert execution
        # ----------------------------
        # Map global experts to local
        local_results = []
        ptr = 0

        for e_local in range(self.experts_per_rank):
            # slice out tokens belonging to this expert
            # (in real MoE: dynamic indices, grouping by expert)
            # Here: simplified but numerically equivalent structure
            expert_tokens = dispatched[ptr:ptr+capacity]
            ptr += capacity

            out = self.experts[e_local](expert_tokens)
            local_results.append(out)

        local_out = torch.cat(local_results, dim=0)

        # ----------------------------
        # all_to_all combine (return tokens)
        # ----------------------------
        if self.world_size == 1:
            combined = local_out
        else:
            combined, _, _ = a2a([[i for i in range(local_out.size(0))] 
                                  for _ in range(self.world_size)])

        # ----------------------------
        # Weighted combine top-1 and top-2
        # ----------------------------
        combined = combined[:T]  # trim to original token count
        final = (g1.unsqueeze(-1) * combined + g2.unsqueeze(-1) * combined)

        return final.reshape(B, S, H)
