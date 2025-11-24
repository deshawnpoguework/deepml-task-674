import torch
import torch.distributed as dist
from moe_core import MoELayer

def run_test(world_size):
    torch.manual_seed(0)
    hidden = 32
    ff = 64
    experts = 4

    if world_size == 1:
        layer = MoELayer(hidden, ff, experts)
        x = torch.randn(2, 8, hidden)
        out = layer(x)
        print("Output shape:", out.shape)
    else:
        dist.init_process_group("nccl", world_size=world_size, rank=0)
        layer = MoELayer(hidden, ff, experts).cuda()
        x = torch.randn(2, 8, hidden).cuda()
        out = layer(x)
        print("Output shape (DDP):", out.shape)

if __name__ == "__main__":
    run_test(world_size=1)
