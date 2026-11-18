"""Measure single-GPU BF16 Qwen3-235B-shaped layer components with CUDA events."""
from datetime import datetime
from itertools import chain
import json
from math import ceil
from pathlib import Path
from statistics import median
import subprocess
import sys

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

run = Path(sys.argv[1])
model_path = Path('vidur-alibabacloud/data/hf_configs/qwen3-235B-A22B_config.json')
model = json.loads(model_path.read_text())
hidden = model['hidden_size']
head_dim = model['head_dim']
q_heads = model['num_attention_heads']
kv_heads = model['num_key_value_heads']
intermediate = model['moe_intermediate_size']
q_width, kv_width = q_heads * head_dim, kv_heads * head_dim
device = torch.device('cuda:0')
dtype = torch.bfloat16
torch.manual_seed(29)
torch.set_num_threads(1)

prefill_grid = (1, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
decode_grid = (1, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)
mlp_grid = (1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
held_out = {'attention_prefill': (1536, 12288), 'attention_decode': (1536, 12288),
            'experts': (192, 3072)}

def random_tensor(*size):
    return torch.randn(size, device=device, dtype=dtype)

def rotate(x, cos, sin):
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin

def attention(length, decode):
    tokens = 1 if decode else length
    activation = random_tensor(tokens, hidden)
    qkv_weight = random_tensor(q_width + 2 * kv_width, hidden)
    out_weight = random_tensor(hidden, q_width)
    kv_cache = tuple(random_tensor(1, kv_heads, length, head_dim) for _ in range(2))
    positions = torch.arange(length - tokens, length, device=device).float()
    frequencies = model['rope_theta'] ** (-torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    angles = torch.outer(positions, frequencies)
    angles = torch.cat((angles, angles), dim=-1)
    cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)

    def run_layer():
        x = F.rms_norm(activation, (hidden,), eps=1e-6)
        q, k, v = F.linear(x, qkv_weight).split((q_width, kv_width, kv_width), dim=-1)
        q = F.rms_norm(q.view(tokens, q_heads, head_dim), (head_dim,), eps=1e-6)
        k = F.rms_norm(k.view(tokens, kv_heads, head_dim), (head_dim,), eps=1e-6)
        q = rotate(q.transpose(0, 1), cos, sin).unsqueeze(0)
        kv_cache[0][..., -tokens:, :].copy_(rotate(k.transpose(0, 1), cos, sin))
        kv_cache[1][..., -tokens:, :].copy_(v.view(tokens, kv_heads, head_dim).transpose(0, 1))
        out = F.scaled_dot_product_attention(q, *kv_cache, is_causal=not decode, enable_gqa=True)
        return F.linear(out.transpose(1, 2).reshape(tokens, q_width), out_weight)
    return run_layer

def experts(copies):
    local = min(4, copies)
    per_expert = ceil(copies / local)
    inp = random_tensor(local, per_expert, hidden)
    gate_up = random_tensor(local, hidden, 2 * intermediate)
    down = random_tensor(local, intermediate, hidden)

    def run_experts():
        gate, up = torch.bmm(inp, gate_up).chunk(2, dim=-1)
        return torch.bmm(F.silu(gate) * up, down)
    return run_experts


def measure(fn):
    output = fn()
    assert torch.isfinite(output).all().item()
    fn()
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    graph.replay()
    torch.cuda.synchronize()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(9):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(round(start.elapsed_time(end) * 1_000_000))
    return samples


started = datetime.now().astimezone().isoformat()
results = {}
profile = {}
with torch.inference_mode(), sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
    for kind, grid, make in (
        ('attention_prefill', prefill_grid, lambda n: attention(n, False)),
        ('attention_decode', decode_grid, lambda n: attention(n, True)),
        ('experts', mlp_grid, experts),
    ):
        results[kind] = {}
        profile[kind] = []
        for n in chain(grid, held_out[kind]):
            values = measure(make(n))
            ns = int(median(values))
            assert min(values) > 0
            results[kind][str(n)] = values
            if n in grid:
                profile[kind].append([n, ns])
            print(kind, n, ns, min(values), max(values), flush=True)
            torch.cuda.empty_cache()

data = {
    'started_at': started, 'finished_at': datetime.now().astimezone().isoformat(),
    'device': torch.cuda.get_device_name(device), 'torch': torch.__version__,
    'cuda_runtime': torch.version.cuda, 'arch': list(torch.cuda.get_device_capability(device)),
    'devices': subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,driver_version',
                                        '--format=csv,noheader'], text=True).splitlines(),
    'visible_devices': __import__('os').environ.get('CUDA_VISIBLE_DEVICES'),
    'samples_ns': results, 'held_out': held_out, 'medians_ns': profile,
    'dtype': str(dtype), 'attention_kernel': 'PyTorch CUDA FlashAttention GQA',
    'mlp_kernel': 'PyTorch BF16 batched matmul and SiLU',
    'samples_per_shape': 9, 'sampler': 'single CUDA graph replay measured by CUDA events',
}
(run/'results/measurements.json').write_text(json.dumps(data, indent=2) + '\n')
