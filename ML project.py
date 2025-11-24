import math
from dataclasses import dataclass
from typing import Optional, Tuple, Literal, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist


DropPolicy = Literal["drop", "dropless"]


@dataclass
class RoutingOutput:
    # Flattened assignments for tokens -> experts
    token_indices: torch.Tensor      # [A]
    expert_indices: torch.Tensor     # [A] (global expert id)
    expert_positions: torch.Tensor   # [A] (0..capacity-1, used for shaping)
    gates: torch.Tensor              # [A]
    topk_indices: torch.Tensor       # [N, 2]
    topk_scores: torch.Tensor        # [N, 2]
    capacity: int
    num_experts: int


class Top2Router(nn.Module):
    """
    Top-2 gating with capacity factor and drop/dropless policies.

    - x: [tokens, d_model]
    - num_experts: total experts (global)
    - capacity_factor: factor * (tokens / num_experts)
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        capacity_factor: float = 1.25,
        drop_policy: DropPolicy = "drop",
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.capacity_factor = capacity_factor
        self.drop_policy = drop_policy

        self.gate = nn.Linear(d_model, num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> RoutingOutput:
        """
        Returns flattened routing assignments + metadata.
        """
        device = x.device
        n_tokens, _ = x.shape
        e = self.num_experts

        logits = self.gate(x)                     # [N, E]
        probs = F.softmax(logits, dim=-1)         # [N, E]

        topk_scores, topk_indices = probs.topk(2, dim=-1)  # [N, 2]

        # Count how many assignments each expert gets (considering top-2)
        flat_expert_idx = topk_indices.reshape(-1)  # [N * 2]
        ones = torch.ones_like(flat_expert_idx, dtype=torch.int32)
        counts = torch.zeros(
            e, dtype=torch.int32, device=device
        ).scatter_add(0, flat_expert_idx, ones)     # [E]

        # Base capacity
        capacity = math.ceil(self.capacity_factor * n_tokens / e)

        if self.drop_policy == "dropless":
            # Make sure we have enough slots for all assignments
            max_assigned = int(counts.max().item())
            capacity = max(capacity, max_assigned)

        # positions per (token, top-k slot) in its expert's queue
        positions = torch.full(
            (n_tokens, 2),
            fill_value=-1,
            dtype=torch.int32,
            device=device,
        )

        # For each expert, rank its incoming assignments by gate score
        for expert_id in range(e):
            mask = topk_indices.eq(expert_id)  # [N, 2]
            if not mask.any():
                continue

            idx = mask.nonzero(as_tuple=False)  # [M, 2] -> (token_idx, k_idx)
            scores_for_expert = topk_scores[idx[:, 0], idx[:, 1]]  # [M]

            # Sort by score descending
            order = torch.argsort(scores_for_expert, descending=True)
            if self.drop_policy == "drop":
                order = order[:capacity]  # keep top capacity
            # dropless: we keep all and rely on a larger capacity

            chosen = idx[order]  # [K, 2]
            k = chosen.size(0)

            positions[chosen[:, 0], chosen[:, 1]] = torch.arange(
                k, device=device, dtype=torch.int32
            )

        # Active assignments: those not dropped (position >= 0)
        active = positions.ge(0)
        active_idx = active.nonzero(as_tuple=False)   # [A, 2]
        if active_idx.numel() == 0:
            # Degenerate fallback: send everything to expert 0
            token_indices = torch.arange(n_tokens, device=device)
            expert_indices = torch.zeros(n_tokens, device=device, dtype=torch.long)
            expert_positions = torch.zeros(n_tokens, device=device, dtype=torch.int32)
            gates = torch.ones(n_tokens, device=device)
        else:
            token_indices = active_idx[:, 0].to(torch.long)                   # [A]
            which_k = active_idx[:, 1]
            expert_indices = topk_indices[token_indices, which_k]             # [A]
            expert_positions = positions[token_indices, which_k]              # [A]
            gates = topk_scores[token_indices, which_k]                       # [A]

        return RoutingOutput(
            token_indices=token_indices,
            expert_indices=expert_indices,
            expert_positions=expert_positions,
            gates=gates,
            topk_indices=topk_indices,
            topk_scores=topk_scores,
            capacity=capacity,
            num_experts=e,
        )


class FeedForwardExpert(nn.Module):
    """Simple MLP expert."""

    def __init__(self, d_model: int, d_hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DenseMoE(nn.Module):
    """
    Unsharded reference MoE: all experts live on a single rank/device.

    Uses top-2 routing; accumulates expert outputs back to token space.
    """

    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        num_experts: int,
        capacity_factor: float = 1.25,
        drop_policy: DropPolicy = "drop",
    ) -> None:
        super().__init__()
        self.router = Top2Router(
            d_model=d_model,
            num_experts=num_experts,
            capacity_factor=capacity_factor,
            drop_policy=drop_policy,
        )
        self.num_experts = num_experts
        self.experts = nn.ModuleList(
            FeedForwardExpert(d_model, d_hidden) for _ in range(num_experts)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [tokens, d_model]
        returns: [tokens, d_model]
        """
        routing = self.router(x)
        token_indices = routing.token_indices
        expert_indices = routing.expert_indices
        gates = routing.gates
        n_tokens, d_model = x.shape

        out = torch.zeros_like(x)

        # Group assignments per expert and apply experts
        for expert_id in range(self.num_experts):
            mask = expert_indices.eq(expert_id)
            if not mask.any():
                continue

            tokens_for_e = token_indices[mask]   # [M]
            gates_for_e = gates[mask].unsqueeze(-1)  # [M, 1]

            x_e = x[tokens_for_e]               # [M, d]
            y_e = self.experts[expert_id](x_e)  # [M, d]
            y_e = y_e * gates_for_e             # weight by gate

            # Tokens can appear twice (top-2), so we accumulate
            out.index_add_(0, tokens_for_e, y_e)

        return out


class ParallelMoE(nn.Module):
    """
    Expert-parallel MoE:
      - experts are sharded across ranks
      - routing is global (same as DenseMoE) but experts are distributed
      - tokens are dispatched via all_to_all to ranks owning experts
      - outputs are gathered back and accumulated to original order

    Assumes:
      num_global_experts % world_size == 0
    """

    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        num_experts: int,
        process_group: Optional[dist.ProcessGroup] = None,
        capacity_factor: float = 1.25,
        drop_policy: DropPolicy = "drop",
    ) -> None:
        super().__init__()

        if not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before using ParallelMoE.")

        self.group = process_group if process_group is not None else dist.group.WORLD
        self.world_size = dist.get_world_size(self.group)
        self.rank = dist.get_rank(self.group)

        if num_experts % self.world_size != 0:
            raise ValueError("num_experts must be divisible by world_size for simple sharding.")

        self.num_experts = num_experts
        self.num_local_experts = num_experts // self.world_size

        self.router = Top2Router(
            d_model=d_model,
            num_experts=num_experts,
            capacity_factor=capacity_factor,
            drop_policy=drop_policy,
        )

        # Local experts: this rank owns experts [rank * L, ..., (rank+1)*L-1]
        self.local_experts = nn.ModuleList(
            FeedForwardExpert(d_model, d_hidden) for _ in range(self.num_local_experts)
        )

    def _local_expert_id(self, global_id: torch.Tensor) -> torch.Tensor:
        return global_id % self.num_local_experts

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [tokens, d_model]
        returns: [tokens, d_model]
        """
        device = x.device
        n_tokens, d_model = x.shape

        routing = self.router(x)
        token_indices = routing.token_indices              # [A]
        expert_indices = routing.expert_indices            # [A] global ids
        gates = routing.gates                              # [A]

        if token_indices.numel() == 0:
            # No routing (degenerate), just zero output
            return torch.zeros_like(x)

        # Figure out which rank owns which expert
        experts_per_rank = self.num_local_experts
        dest_ranks = expert_indices // experts_per_rank    # [A]
        local_expert_ids = self._local_expert_id(expert_indices)  # [A]

        # We will:
        #  1. Reorder assignments by dest_ranks
        #  2. all_to_all the token features
        #  3. Run local experts on received tokens
        #  4. all_to_all back the expert outputs
        #  5. Accumulate outputs per original token

        # Sort assignments by dest rank so each rank's slice is contiguous
        order = torch.argsort(dest_ranks)
        token_indices = token_indices[order]
        expert_indices = expert_indices[order]
        local_expert_ids = local_expert_ids[order]
        gates = gates[order]
        dest_ranks = dest_ranks[order]

        world_size = self.world_size

        # How many assignments go to each rank from THIS rank?
        send_counts = torch.bincount(
            dest_ranks,
            minlength=world_size,
        )  # [world_size]
        send_counts = send_counts.to(torch.int64)

        # Gather send_counts from all ranks so everyone knows recv_counts
        send_counts_list = [
            torch.zeros_like(send_counts) for _ in range(world_size)
        ]
        dist.all_gather(send_counts_list, send_counts, group=self.group)
        recv_counts = torch.stack(send_counts_list, dim=0)[:, self.rank].contiguous()
        # recv_counts[i]: how many tokens rank i will send to me

        # Prepare splitting indices
        send_splits = send_counts.tolist()
        recv_splits = recv_counts.tolist()

        # Build feature tensor for assignments (tokens we need to send)
        x_flat = x[token_indices]             # [A, d_model]
        gates_flat = gates.unsqueeze(-1)      # [A, 1]
        local_expert_flat = local_expert_ids  # [A]
        origin_token_flat = token_indices     # [A]

        # We'll all_to_all features and metadata separately
        def split_tensor(t: torch.Tensor, splits: List[int]) -> List[torch.Tensor]:
            if sum(splits) == 0:
                return [t.new_zeros((0,) + t.shape[1:]) for _ in splits]
            chunks = []
            offset = 0
            for s in splits:
                chunks.append(t[offset : offset + s])
                offset += s
            return chunks

        x_chunks = split_tensor(x_flat, send_splits)
        gates_chunks = split_tensor(gates_flat, send_splits)
        expert_chunks = split_tensor(local_expert_flat, send_splits)
        origin_chunks = split_tensor(origin_token_flat, send_splits)

        # all_to_all for features
        x_recv = [torch.empty((s, d_model), device=device, dtype=x.dtype) for s in recv_splits]
        dist.all_to_all(x_recv, x_chunks, group=self.group)

        # all_to_all for gates
        gates_recv = [torch.empty((s, 1), device=device, dtype=gates_flat.dtype) for s in recv_splits]
        dist.all_to_all(gates_recv, gates_chunks, group=self.group)

        # all_to_all for local_expert_ids
        expert_recv = [torch.empty((s,), device=device, dtype=local_expert_flat.dtype) for s in recv_splits]
        dist.all_to_all(expert_recv, expert_chunks, group=self.group)

        # all_to_all for origin token indices (to send outputs back later)
        origin_recv = [torch.empty((s,), device=device, dtype=origin_token_flat.dtype) for s in recv_splits]
        dist.all_to_all(origin_recv, origin_chunks, group=self.group)

        x_recv_flat = torch.cat(x_recv, dim=0) if x_recv else x.new_zeros((0, d_model))
        gates_recv_flat = torch.cat(gates_recv, dim=0) if gates_recv else x.new_zeros((0, 1))
        expert_recv_flat = torch.cat(expert_recv, dim=0) if expert_recv else torch.empty(0, dtype=torch.long, device=device)
        origin_recv_flat = torch.cat(origin_recv, dim=0) if origin_recv else torch.empty(0, dtype=torch.long, device=device)

        # Now we are on each rank, with tokens that should be processed by our local experts.
        # Group them per local expert.
        out_local_flat = torch.zeros_like(x_recv_flat)

        for local_eid in range(self.num_local_experts):
            mask = expert_recv_flat.eq(local_eid)
            if not mask.any():
                continue
            idx_e = mask.nonzero(as_tuple=False).squeeze(-1)
            x_e = x_recv_flat[idx_e]            # [M, d]
            gates_e = gates_recv_flat[idx_e]    # [M, 1]
            y_e = self.local_experts[local_eid](x_e) * gates_e
            out_local_flat[idx_e] = y_e

        # Now we need to send these processed tokens back to their origin ranks
        # using the inverse of the routing above.
        # The easiest is to re-use the same split sizes but swap send/recv.
        out_local_chunks = split_tensor(out_local_flat, recv_splits)
        origin_chunks_back = split_tensor(origin_recv_flat, recv_splits)

        # Prepare recv buffers on each rank (back to origin)
        out_back_recv = [
            torch.empty((s, d_model), device=device, dtype=x.dtype) for s in send_splits
        ]
        origin_back_recv = [
            torch.empty((s,), device=device, dtype=origin_token_flat.dtype) for s in send_splits
        ]

        dist.all_to_all(out_back_recv, out_local_chunks, group=self.group)
        dist.all_to_all(origin_back_recv, origin_chunks_back, group=self.group)

        out_back_flat = torch.cat(out_back_recv, dim=0) if out_back_recv else x.new_zeros((0, d_model))
        origin_back_flat = torch.cat(origin_back_recv, dim=0) if origin_back_recv else torch.empty(0, dtype=torch.long, device=device)

        # Finally, accumulate back to original token positions
        out = torch.zeros_like(x)
        if origin_back_flat.numel() > 0:
            out.index_add_(0, origin_back_flat, out_back_flat)

        return out


# --------- Simple parity check harness (single file) ---------


def _init_dist(rank: int, world_size: int, backend: str = "nccl", port: int = 23456):
    dist.init_process_group(
        backend=backend,
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    torch.cuda.set_device(rank)


def _parallel_worker(rank: int, world_size: int, seed: int = 0):
    _init_dist(rank, world_size)

    d_model = 64
    d_hidden = 128
    num_experts = 4
    seq_len = 32
    batch = 2

    torch.manual_seed(seed)
    x = torch.randn(batch * seq_len, d_model, device=rank)

    dense = DenseMoE(
        d_model=d_model,
        d_hidden=d_hidden,
        num_experts=num_experts,
        capacity_factor=1.25,
        drop_policy="dropless",
    ).to(rank)

    # Make all ranks start from the same dense parameters
    with torch.no_grad():
        for p in dense.parameters():
            dist.broadcast(p, src=0)

    parallel = ParallelMoE(
        d_model=d_model,
        d_hidden=d_hidden,
        num_experts=num_experts,
        process_group=dist.group.WORLD,
        capacity_factor=1.25,
        drop_policy="dropless",
    ).to(rank)

    # Copy dense parameters into parallel's experts (for parity)
    with torch.no_grad():
        # Router weights
        parallel.router.gate.weight.copy_(dense.router.gate.weight)
        # Experts: map global expert id to rank/local id
        experts_per_rank = parallel.num_local_experts
        for g_eid in range(num_experts):
            dest_rank = g_eid // experts_per_rank
            local_eid = g_eid % experts_per_rank
            if dest_rank == rank:
                parallel.local_experts[local_eid].load_state_dict(
                    dense.experts[g_eid].state_dict()
                )

    x = x.requires_grad_(True)
    x_dense = x.clone().detach().requires_grad_(True)

    y_dense = dense(x_dense)
    y_parallel = parallel(x)

    # Check forward parity
    dist.all_reduce(y_parallel, op=dist.ReduceOp.SUM)
    if rank == 0:
        max_diff = (y_parallel - y_dense).abs().max().item()
        print(f"[world_size={world_size}] forward max diff: {max_diff:.6e}")

    # Backward parity
    grad_out = torch.randn_like(y_dense)
    y_dense.backward(grad_out)
    y_parallel.backward(grad_out)

    dist.all_reduce(x.grad, op=dist.ReduceOp.SUM)
    if rank == 0:
        max_grad_diff = (x.grad - x_dense.grad).abs().max().item()
        print(f"[world_size={world_size}] grad max diff: {max_grad_diff:.6e}")

    dist.destroy_process_group()


def run_parity(world_size: int = 2):
    """
    Call this via torchrun or spawn:
      torch.multiprocessing.spawn(run_parity, args=(world_size,), nprocs=world_size)
    """
    import torch.multiprocessing as mp

    mp.spawn(_parallel_worker, args=(world_size,), nprocs=world_size, join=True)
