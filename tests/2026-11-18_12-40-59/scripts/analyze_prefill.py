"""Attribute TTFT to time before and after the first prefill segment starts."""

from datetime import datetime
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys

root = Path(sys.argv[1])
started = datetime.now().astimezone().isoformat()
summary = json.loads((root / 'summary.json').read_text())
metrics = []
input_hashes = {}
for row in summary['runs']:
    rate = row['rate_rps']
    directory = root / 'results' / f'load-{rate}rps'
    path = directory / 'results/execution.json'
    raw = path.read_bytes()
    input_hashes[str(path)] = sha256(raw).hexdigest()
    p = json.loads(raw)['p0']
    first_compute = {s['batch']: s['start_ns'] for s in p['segments']
                     if s['layer'] == 0 and s['kind'] == 'attention'}
    requests = json.loads((directory / 'requests.json').read_text())['requests']
    assert len(first_compute) == len(requests) == row['requests_completed']
    waits = sorted(first_compute[f"{r['id']}/p"] - r['arrival_ns'] for r in requests)
    processing = sorted(r['token_ns'][0] - first_compute[f"{r['id']}/p"] for r in requests)
    assert min(waits) >= 0 and min(processing) > 0
    def percentiles(samples):
        return {'p50_ns': samples[ceil(len(samples) / 2) - 1],
                'p95_ns': samples[ceil(len(samples) * .95) - 1]}
    metrics.append({'rate_rps': rate, 'requests': len(requests),
                    'before_prefill_compute': percentiles(waits),
                    'from_prefill_compute_to_first_token': percentiles(processing)})
result = {'started': started, 'finished': datetime.now().astimezone().isoformat(),
          'command': sys.argv, 'environment': sys.executable, 'exit_code': 0,
          'input_sha256': input_hashes, 'script_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
          'per_rate': metrics}
(root / 'results/prefill_timing.json').write_text(json.dumps(result, indent=2) + '\n')
for row in metrics:
    print(row)
