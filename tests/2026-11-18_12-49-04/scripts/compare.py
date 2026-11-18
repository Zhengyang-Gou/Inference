"""Compare layer-ready and whole-prefill KV transfers using identical input files."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from math import ceil
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import traceback
import json

ROOT = Path(sys.argv[1])
REPO = Path.cwd()
PROFILE = ROOT / 'inputs/profile.json'
NATIVE = REPO / 'tests/2026-11-18_12-00-53/build/flowsim'
RATES = (25, 75, 125, 200, 400)
SEED = 29
PRIOR = REPO / "tests/2026-11-18_12-40-59"
MODES = ("layer_ready", "prefill_done")
LAYERS = tuple(range(4))
COUNT = 96
OUTPUT = 16
INPUTS = ROOT / 'inputs/configs'
def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, description):
    if not condition:
        raise AssertionError(description)


def stats(samples):
    ordered = sorted(samples)
    return {
        'n': len(ordered),
        'p50_ns': ordered[ceil(len(ordered) * .50) - 1],
        'p95_ns': ordered[ceil(len(ordered) * .95) - 1],
        'max_ns': ordered[-1],
    }


def metrics(records):
    return {
        'ttft': stats([r['ttft_ns'] for r in records]),
        'itl': stats([gap for r in records for gap in r['itl_ns']]),
        'first_itl': stats([r['itl_ns'][0] for r in records]),
        'later_itl': stats([gap for r in records for gap in r['itl_ns'][1:]]),
    }


def verify_run(run, expected, rate, mode):
    summary = read(run / 'run_summary.json')
    config = read(run / 'config_snapshot.json')
    require(config['kv_transfer_timing'] == mode, 'transfer timing snapshot')
    snapshot = config['scenario']
    engine = summary['engine']
    require(summary['complete'] and not any(summary[k] for k in (
        'incomplete', 'cancelled_or_timed_out', 'violations', 'rejected')), 'requests and invariants')
    require(summary['finished'] == summary['requests'] == COUNT, 'request count')
    require(summary['tokens'] == COUNT * OUTPUT, 'output token count')
    require(not {'gate', 'kv_scheduler', 'prediction'} & summary.keys(), 'ready policy only')
    require(not snapshot['documents']['slos'], 'no SLO documents')
    require('slo' not in snapshot['documents']['workloads'][0], 'no workload SLO')
    require(engine['submitted'] == engine['completed'] == engine['callbacks'] > 0, 'network completion')
    require(not any(engine[k] for k in ('outstanding', 'aborted', 'failed_submits', 'duplicate_flow_attempts')),
            'network cleanup')
    ledger = summary['ledger']
    require(not ledger['invariant_problems'], 'ledger invariants')
    require(ledger['totals']['occupied_bytes'] == ledger['totals']['reserved_bytes'] == 0, 'ledger cleanup')
    reported = {r['id']: r for r in read(run / 'requests.json')['requests']}
    tokens = {}
    with (run / 'tokens.jsonl').open() as lines:
        for line in lines:
            row = json.loads(line)
            times = tokens.setdefault(row['request'], [])
            require(row['token'] == len(times), 'token indices')
            times.append(row['emit_ns'])
    ids = {r['id'] for r in expected}
    require(reported.keys() == tokens.keys() == ids, 'all requested IDs recorded')

    queue = {f'request:{ident}': [] for ident in ids}
    arrived = {f'request:{ident}': {} for ident in ids}
    with (run / 'results/event_log.jsonl').open() as events:
        for line in events:
            event = json.loads(line)
            kind = event['kind']
            if kind == 'kv_transfer_start':
                queue[event['request']].append(event)
            if kind == 'kv_transfer_complete':
                layer = event['payload']['layer']
                require(layer not in arrived[event['request']], 'unique layer completion')
                arrived[event['request']][layer] = event['sim_time_ns']
    records = []
    transfer_bytes = 0
    transfers = 0
    for request in expected:
        ident = request['id']
        observed = reported[ident]
        times = tokens[ident]
        ttft = times[0] - request['arrival']
        gaps = [last - first for first, last in zip(times, times[1:])]
        require(ttft == observed['ttft_ns'] and ttft >= 0, f'{ident} TTFT')
        require(times == observed['token_ns'] and gaps == observed['inter_token_ns'], f'{ident} ITL')
        require(min(gaps) >= 0 and len(times) == observed['emitted_tokens'] == OUTPUT, f'{ident} tokens')
        require(observed['arrival_ns'] == request['arrival'] and
                observed['prompt_tokens'] == request['prompt_tokens'], f'{ident} input')
        starts = queue[f'request:{ident}']
        destinations = arrived[f'request:{ident}']
        require(tuple(sorted(destinations)) == LAYERS and
                max(destinations.values()) == observed['decode_start_ns'], f'{ident} decode waits for all layers')
        expected_bytes = request['prompt_tokens'] * 256
        if mode == 'prefill_done':
            require(len(starts) == 1 and starts[0]['payload']['layers'] == list(LAYERS)
                    and starts[0]['payload']['bytes'] == expected_bytes * len(LAYERS)
                    and starts[0]['sim_time_ns'] == observed['prefill_done_ns']
                    and len(set(destinations.values())) == 1, f'{ident} whole-prompt transfer')
        else:
            require(tuple(event['payload']['layer'] for event in starts) == LAYERS
                    and all(event['payload']['bytes'] == expected_bytes for event in starts)
                    and all(event['sim_time_ns'] < observed['prefill_done_ns'] for event in starts[:-1])
                    and starts[-1]['sim_time_ns'] == observed['prefill_done_ns'], f'{ident} overlap')
        require(not any(event['payload']['gated'] for event in starts), f'{ident} ungated')
        transfer_bytes += sum(event['payload']['bytes'] for event in starts)
        transfers += len(starts)
        records.append({'id': ident, 'prompt_tokens': request['prompt_tokens'], 'ttft_ns': ttft,
                        'itl_ns': gaps, 'handoff_ns': observed['decode_start_ns'] - times[0]})
    write(run / 'results/latency_from_tokens.json', records)
    groups = {str(length): metrics([r for r in records if r['prompt_tokens'] == length])
              for length in (1024, 16384)}
    return {
        'rate_rps': rate, 'requests_planned': COUNT, 'requests_completed': summary['finished'],
        'output_tokens': summary['tokens'], 'simulated_ns': summary['simulated_time_ns'],
        'last_arrival_ns': expected[-1]['arrival'], 'flow_count': engine['completed'],
        'network_bytes': engine['bytes_submitted'], 'kv_transfers': transfers, 'kv_bytes': transfer_bytes,
        'handoff': stats([r['handoff_ns'] for r in records]), 'mode': mode,
        'all': metrics(records), 'by_prompt_tokens': groups,
        'ttft_by_half': {'first': metrics(records[:COUNT//2])['ttft'],
                         'second': metrics(records[COUNT//2:])['ttft']},
    }


def execute(args):
    rate, mode = args
    scenario = INPUTS / f'scenarios/load-{rate}rps.json'
    expected = read(INPUTS / f'workloads/{scenario.stem}.json')['requests']
    title = f'{scenario.stem}-{mode}'
    path = ROOT / 'results' / title
    command = [sys.executable, '-m', 'inference_sim', 'run', '--stage', 'M',
               '--scenario', str(scenario), '--run-dir', str(path), '--build-dir', str(NATIVE),
               '--profile', str(PROFILE)]
    if mode == 'prefill_done':
        command.append('--kv-after-prefill')
    result = {'rate_rps': rate, 'mode': mode, 'command': command, 'status': 'failed'}
    wall_start = perf_counter()
    try:
        with (ROOT / f'logs/{title}.log').open('w') as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=240)
        result['exit_code'] = process.returncode
        result['simulation_wall_s'] = round(perf_counter() - wall_start, 6)
        require(process.returncode == 0, f'CLI exit {process.returncode}')
        result.update(verify_run(path, expected, rate, mode))
        result['status'] = 'passed'
    except Exception:
        result['error'] = traceback.format_exc()
    write(ROOT / f'results/{title}-verified.json', result)
    print(title, result['status'], result.get('simulation_wall_s'), flush=True)
    return result


def compare_runs(runs):
    prior = {r['rate_rps']: r for r in read(PRIOR / 'summary.json')['runs']}
    results = []
    for rate in RATES:
        by_mode = {r['mode']: r for r in runs if r['rate_rps'] == rate}
        base, bulk = (by_mode[mode] for mode in MODES)
        require(base['status'] == bulk['status'] == 'passed', f'{rate} both cases passed')
        require(base['all'] == prior[rate]['all'], f'{rate} layer-ready latency matches the previous run')
        require(base['network_bytes'] == bulk['network_bytes'], f'{rate} equal total network bytes')
        require(base['kv_bytes'] == bulk['kv_bytes'] == 402653184 + 75497472, f'{rate} equal KV bytes')
        require(base['kv_transfers'] == COUNT * len(LAYERS) and bulk['kv_transfers'] == COUNT
                and base['flow_count'] - bulk['flow_count'] == COUNT * (len(LAYERS) - 1),
                f'{rate} the number of KV flows matches the two transfer modes')
        paths = [ROOT / 'results' / f'load-{rate}rps-{mode}' / 'results/latency_from_tokens.json'
                 for mode in MODES]
        earlier, later = (read(path) for path in paths)
        require([r['id'] for r in earlier] == [r['id'] for r in later], f'{rate} requests paired by ID')
        paired = {}
        for name, cohort in [('all', None), ('1024', 1024), ('16384', 16384)]:
            same = [(a, b) for a, b in zip(earlier, later)
                    if cohort is None or a['prompt_tokens'] == cohort]
            paired[name] = {
                'first_itl_ns': stats([b['itl_ns'][0] - a['itl_ns'][0] for a, b in same]),
                'ttft_ns': stats([b['ttft_ns'] - a['ttft_ns'] for a, b in same]),
                'handoff_ns': stats([b['handoff_ns'] - a['handoff_ns'] for a, b in same]),
            }
        results.append({'rate_rps': rate, 'prefill_done_minus_layer_ready': paired})
    return results


started = datetime.now().astimezone()
runs = []
error = None
comparisons = []
try:
    for path in (ROOT / 'inputs').rglob('*.json'):
        require(digest(path) == digest(PRIOR / path.relative_to(ROOT)), f'prior experiment input: {path}')
    with ThreadPoolExecutor(max_workers=4) as executor:
        runs = list(executor.map(execute, ((rate, mode) for rate in RATES for mode in MODES)))
    comparisons = compare_runs(runs)
except Exception:
    error = traceback.format_exc()
    print(error, flush=True)
sources = [p for d in (REPO / 'src/inference_sim',
                       REPO / 'astra-sim-alibabacloud/astra-sim/network_frontend/flowsim',
                       ROOT / 'inputs', ROOT / 'scripts')
           for p in d.rglob('*') if p.is_file() and p.suffix in ('.py', '.cc', '.h', '.json')]
write(ROOT / 'source_manifest.json', {str(p.relative_to(REPO)): digest(p) for p in sorted(sources)})
passed = sum(row['status'] == 'passed' for row in runs)
exit_code = int(passed != len(RATES) * len(MODES) or error is not None)
write(ROOT / 'summary.json', {
    'planned': len(RATES) * len(MODES), 'executed': len(runs), 'passed': passed, 'failed': len(runs) - passed,
    'skipped': 0, 'unexecuted': len(RATES) * len(MODES) - len(runs), 'setup_error': error,
    'description': 'Paired mode comparison using prior sweep inputs; no SLO targets or gate.',
    'comparisons': comparisons,
    'seed': SEED, 'output_tokens_per_request': OUTPUT,
    'percentile_method': 'nearest-rank; ITL pools all adjacent output-token intervals',
    'runs': [{k: v for k, v in run.items() if k != 'command'} for run in runs],
})
write(ROOT / 'meta.json', {
    'purpose': 'Compare the timing and aggregation of KV handoff on the 64-GPU MoE request path',
    'environment': 'simai', 'timezone': 'Asia/Shanghai', 'python': sys.executable,
    'python_version': sys.version, 'started_at': started.isoformat(),
    'finished_at': datetime.now().astimezone().isoformat(),
    'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    'submodules': subprocess.check_output(['git', 'submodule', 'status', '--recursive'], text=True).splitlines(),
    'native_build': str(NATIVE), 'native_libraries': {p.name: digest(p) for p in NATIVE.glob('simai_flowsim/*.so')},
    'exit_code': exit_code, 'commands': [run['command'] for run in runs],
})
raise SystemExit(exit_code)
