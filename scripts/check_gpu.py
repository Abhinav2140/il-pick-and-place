"""Verify the PyTorch build actually runs on this GPU (not just is_available())."""
import time
import torch

print("torch:", torch.__version__, "| CUDA build:", torch.version.cuda)
print("is_available:", torch.cuda.is_available())
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
arch = f"sm_{cap[0]}{cap[1]}"
print("device:", name, "| capability:", arch)
print("build arch list:", torch.cuda.get_arch_list())
print(f"{arch} kernels in build:", arch in torch.cuda.get_arch_list())

# Real work on the GPU, compared against the CPU result
torch.manual_seed(0)
a, b = torch.randn(2048, 2048), torch.randn(2048, 2048)
cpu = a @ b
t0 = time.perf_counter()
gpu = (a.cuda() @ b.cuda())
torch.cuda.synchronize()            # surface async CUDA errors HERE
dt = time.perf_counter() - t0
max_err = (gpu.cpu() - cpu).abs().max().item()
print(f"matmul on GPU OK in {dt*1000:.1f} ms (incl. transfer + warmup), max |gpu-cpu| = {max_err:.2e}")
print("memory allocated:", torch.cuda.memory_allocated() // 2**20, "MiB")
