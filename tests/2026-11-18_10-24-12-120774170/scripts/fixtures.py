"""Reproducible workloads for the K and L acceptance runs."""

import copy
import json
from itertools import permutations
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def req(name, at, prompt=32, output=3, slo="loose"):
    return {"id": name, "arrival": at / 1_000_000, "prompt_tokens": prompt,
            "max_output_tokens": output, "slo": slo}


def fixture(root, name, requests, *, tp=1, p=1, d=1, window=5000, wait=1000000,
            binding="window", gate="ready", capacity=1 << 30, speeds=None,
            missing=(), tight_itl=.75, tight_ttft=.05, seed=1, fixed_pairs=None):
    out = root / "inputs" / "scenarios" / name
    out.mkdir(parents=True, exist_ok=False)
    template = {path.stem: read(path) for path in (root / "inputs/template").glob("*.json")}
    deployment = template["deployment"]
    topology = template["topology"]
    instances = []
    owners = {}
    for role, count, suffix in (("prefill", p, "p"), ("decode", d, "d")):
        for i in range(count):
            instance = copy.deepcopy(next(x for x in template["deployment"]["instances"]
                                          if x["role"] == role))
            instance["id"] = f"{suffix}{i}"
            begin = len(owners)
            gpus = list(range(begin, begin + tp))
            owners.update({gpu: instance["id"] for gpu in gpus})
            instance["placement"][0]["gpus"] = gpus
            instance["parallel"]["tp"] = tp
            instances.append(instance)
    deployment["instances"] = instances
    topology["nodes"][0]["gpus"] = [
        {"index": gpu, "memory_bytes": capacity if isinstance(capacity, int)
         else capacity.get(owner, 1 << 30)}
        for gpu, owner in owners.items()
    ]
    topology["links"] = [
        {"src": f"node0/gpu{i}", "dst": f"node0/gpu{j}",
         "bandwidth_gbps": (speeds or {}).get((owners[i], owners[j]), 100.0), "latency_us": 0.5}
        for i, j in permutations(owners, 2) if (owners[i], owners[j]) not in missing
    ]
    scenario = template["scenario"]
    scenario["id"] = f"case-{name}"
    scenario["stage"] = "K"
    scenario["seed"] = seed
    scenario["bindings"] = [
        {"request": request["id"],
         "prefill_instance": (fixed_pairs or {}).get(request["id"], ("p0", "d0"))[0],
         "decode_instance": (fixed_pairs or {}).get(request["id"], ("p0", "d0"))[1]}
        for request in requests if binding == "fixed"
    ]
    template["policy"]["binding"] = {"mode": binding, "window_ms": window / 1_000_000,
                                     "max_wait_ms": wait / 1_000_000}
    template["policy"]["kv_gate"].update(mode=gate, budget_window_ms=.8, concurrency=2)
    template["workload"].update(requests=requests, seed=seed)
    template["slo-tight"].update(itl_ms=tight_itl, ttft_ms=tight_ttft)
    template["slo-loose"].update(itl_ms=10, ttft_ms=2)
    for stem, document in template.items():
        if "source" in document:
            document["source"]["reference"] = "synthetic K/L acceptance"
        write(out / f"{stem}.json", document)
    return out / "scenario.json"
