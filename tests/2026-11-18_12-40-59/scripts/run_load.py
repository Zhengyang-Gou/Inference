"""Run a fixed-arrival-rate sweep and verify latency from raw token timestamps."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from math import ceil
from pathlib import Path
import random
import shutil
import subprocess
import sys
from time import perf_counter
import traceback
import json

from inference_sim.config import load_scenario
from inference_sim.contracts import SimulationError

ROOT = Path(sys.argv[1])
REPO = Path.cwd()
PROFILE = ROOT / 'inputs/profile.json'
NATIVE = REPO / 'tests/2026-11-18_12-00-53/build/flowsim'
RATES = (25, 75, 125, 200, 400)
SEED = 29
COUNT = 96
OUTPUT = 16
INPUTS = ROOT / 'inputs/configs'
BASE_INPUTS = (
    'topologies/leaf-spine-64gpu.json',
    'deployments/pd-ep32-64gpu.json',
    'models/synthetic-moe-128experts.json',
)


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


def input_documents():
    source = {'type': 'synthetic', 'reference': 'M 64 GPU fixed-arrival-rate load sweep, seed 29'}
    for relative in BASE_INPUTS:
        dst = INPUTS / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / 'configs' / relative, dst)
    shutil.copyfile(REPO / 'profiles/compute/linear-synthetic.json', PROFILE)
    policy = {
        'kind': 'policy', 'schema_version': 1, 'id': 'ep32-ready',
        'source': source, 'binding': {'mode': 'fixed'},
        'kv_gate': {'mode': 'ready'}, 'prediction': {'enabled': False},
    }
    write(INPUTS / 'policies/ep32-ready.json', policy)
    lengths = [1024] * 72 + [16384] * 24
    random.Random(SEED).shuffle(lengths)
    docs = {}
    for rate in RATES:
        name = f'load-{rate}rps'
        requests = [
            {'id': f'req-{i:03}', 'arrival': i * 10**9 // rate,
             'prompt_tokens': prompt, 'max_output_tokens': OUTPUT}
            for i, prompt in enumerate(lengths)
        ]
        workload = {
            'kind': 'workload', 'schema_version': 1, 'id': name, 'source': source,
            'seed': SEED, 'time_unit': 'ns', 'arrival_model': 'explicit', 'requests': requests,
        }
        write(INPUTS / f'workloads/{name}.json', workload)
        scenario = {
            'kind': 'scenario', 'schema_version': 1, 'id': name, 'stage': 'M', 'seed': SEED,
            'includes': [*(f'../{p}' for p in BASE_INPUTS),
                         '../policies/ep32-ready.json', f'../workloads/{name}.json'],
            'policy': policy['id'], 'workload': name,
            'bindings': [{'request': r['id'], 'prefill_instance': 'p0', 'decode_instance': 'd0'}
                         for r in requests],
            'run': {'drain_timeout_ms': 10000},
        }
        path = INPUTS / f'scenarios/{name}.json'
        write(path, scenario)
        docs[rate] = (path, requests)

    later_policy = INPUTS / 'policies/ep32-slo-no-targets.json'
    policy['id'] = later_policy.stem
    policy['kv_gate'] = {'mode': 'slo'}
    policy['prediction'] = {'enabled': True}
    write(later_policy, policy)
    diagnostic = read(docs[RATES[0]][0])
    diagnostic['id'] = 'missing-slo-rejection'
    diagnostic['includes'] = [f'../policies/{later_policy.name}' if p == '../policies/ep32-ready.json'
                              else p for p in diagnostic['includes']]
    diagnostic['policy'] = later_policy.stem
    diagnostic_path = INPUTS / 'scenarios/missing-slo-rejection.json'
    write(diagnostic_path, diagnostic)
    try:
        load_scenario(diagnostic_path, stage='M')
    except SimulationError as exc:
        details = [{'code': d.code.value, 'path': d.path, 'message': d.message} for d in exc.diagnostics]
        write(ROOT / 'logs/missing-slo-validation.json', details)
        require(any(d['path'].endswith('.slo') and d['code'] == 'CONFIG_MISSING_FIELD'
                    for d in details), details)
    else:
        raise AssertionError('SLO ordering accepted a missing target')
    return docs


def verify_run(run, expected, rate):
    summary = read(run / 'run_summary.json')
    snapshot = read(run / 'config_snapshot.json')['scenario']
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

    records = []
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
        records.append({'id': ident, 'prompt_tokens': request['prompt_tokens'], 'ttft_ns': ttft,
                        'itl_ns': gaps})
    write(run / 'results/latency_from_tokens.json', records)
    groups = {str(length): metrics([r for r in records if r['prompt_tokens'] == length])
              for length in (1024, 16384)}
    return {
        'rate_rps': rate, 'requests_planned': COUNT, 'requests_completed': summary['finished'],
        'output_tokens': summary['tokens'], 'simulated_ns': summary['simulated_time_ns'],
        'last_arrival_ns': expected[-1]['arrival'], 'flow_count': engine['completed'],
        'all': metrics(records), 'by_prompt_tokens': groups,
        'ttft_by_half': {'first': metrics(records[:COUNT//2])['ttft'],
                         'second': metrics(records[COUNT//2:])['ttft']},
    }


def execute(args):
    rate, (scenario, expected) = args
    path = ROOT / f'results/{scenario.stem}'
    command = [sys.executable, '-m', 'inference_sim', 'run', '--stage', 'M',
               '--scenario', str(scenario), '--run-dir', str(path), '--build-dir', str(NATIVE),
               '--profile', str(PROFILE)]
    result = {'rate_rps': rate, 'command': command, 'status': 'failed'}
    wall_start = perf_counter()
    try:
        with (ROOT / f'logs/{scenario.stem}.log').open('w') as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=240)
        result['exit_code'] = process.returncode
        result['simulation_wall_s'] = round(perf_counter() - wall_start, 6)
        require(process.returncode == 0, f'CLI exit {process.returncode}')
        result.update(verify_run(path, expected, rate))
        result['status'] = 'passed'
    except Exception:
        result['error'] = traceback.format_exc()
    write(ROOT / f'results/{scenario.stem}-verified.json', result)
    print(scenario.stem, result['status'], result.get('simulation_wall_s'), flush=True)
    return result


started = datetime.now().astimezone()
runs = []
error = None
try:
    docs = input_documents()
    with ThreadPoolExecutor(max_workers=3) as executor:
        runs = list(executor.map(execute, docs.items()))
except Exception:
    error = traceback.format_exc()
    print(error, flush=True)
sources = [p for d in (REPO / 'src/inference_sim',
                       REPO / 'astra-sim-alibabacloud/astra-sim/network_frontend/flowsim',
                       ROOT / 'inputs', ROOT / 'scripts')
           for p in d.rglob('*') if p.is_file() and p.suffix in ('.py', '.cc', '.h', '.json')]
write(ROOT / 'source_manifest.json', {str(p.relative_to(REPO)): digest(p) for p in sorted(sources)})
passed = sum(row['status'] == 'passed' for row in runs)
exit_code = int(passed != len(RATES) or error is not None)
write(ROOT / 'summary.json', {
    'planned': len(RATES), 'executed': len(runs), 'passed': passed, 'failed': len(runs) - passed,
    'skipped': 0, 'unexecuted': len(RATES) - len(runs), 'setup_error': error,
    'description': 'Fixed intervals, 96 requests with the same seed-29 prompt order per load; no SLO targets or gate.',
    'seed': SEED, 'output_tokens_per_request': OUTPUT,
    'percentile_method': 'nearest-rank; ITL pools all adjacent output-token intervals',
    'runs': [{k: v for k, v in run.items() if k != 'command'} for run in runs],
})
write(ROOT / 'meta.json', {
    'purpose': 'TTFT and ITL measurement through the 64-GPU MoE request path',
    'environment': 'simai', 'timezone': 'Asia/Shanghai', 'python': sys.executable,
    'python_version': sys.version, 'started_at': started.isoformat(),
    'finished_at': datetime.now().astimezone().isoformat(),
    'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    'submodules': subprocess.check_output(['git', 'submodule', 'status', '--recursive'], text=True).splitlines(),
    'native_build': str(NATIVE), 'native_libraries': {p.name: digest(p) for p in NATIVE.glob('simai_flowsim/*.so')},
    'exit_code': exit_code, 'commands': [run['command'] for run in runs],
})
raise SystemExit(exit_code)
