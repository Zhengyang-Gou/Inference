from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from time import perf_counter_ns
import traceback

from inference_sim.bridge.engine import FlowEngine
from inference_sim.config import load_scenario
from inference_sim.contracts import SimulationError

root = Path(sys.argv[1])
base = Path('tests/2026-11-18_10-37-02')
build = Path('tests/2026-11-18_10-20-30/build/flowsim').resolve()
profile = base / 'inputs/profile.json'
results = root / 'results'


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(['git', *args])


command_results = []


def run(name, directory):
    args = [sys.executable, '-m', 'inference_sim', 'run', '--stage', 'L',
            '--scenario', str(directory / 'scenario.json'), '--run-dir', str(results / name),
            '--build-dir', str(build), '--profile', str(root / 'inputs/profile.json'), '--predict']
    before = perf_counter_ns()
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    row = {'name': name, 'argv': args, 'exit_code': result.returncode, 'wall_ns': perf_counter_ns() - before}
    command_results.append(row)
    (root / 'logs' / f'{name}.log').write_text(result.stdout)
    return result


source = {'reference': '64 GPU topology design; test-only inputs', 'type': 'synthetic'}
nodes = [{'id': f'{role}{leaf}', 'rack': f'rack{leaf}', 'gpus': [
    {'index': gpu, 'memory_bytes': 80 * 2**30} for gpu in range(8)]}
    for leaf in range(4) for role in ('p', 'd')]
endpoints = [f'{node["id"]}/gpu{gpu["index"]}' for node in nodes for gpu in node['gpus']]
switches = [f'leaf{i}' for i in range(4)] + [f'spine{i}' for i in range(4)] + [f'fabric{i}' for i in range(8)]
links = []


def connect(a, b, bandwidth, latency):
    for src, dst in ((a, b), (b, a)):
        links.append({'src': src, 'dst': dst, 'bandwidth_gbps': bandwidth, 'latency_us': latency})


for index, node in enumerate(nodes):
    for gpu in range(8):
        gpu_name = f'{node["id"]}/gpu{gpu}'
        connect(gpu_name, f'leaf{index // 2}', 400, 0.5)
        connect(gpu_name, f'fabric{index}', 1280, 0.25)
for leaf in range(4):
    for spine in range(4):
        connect(f'leaf{leaf}', f'spine{spine}', 1600, 1.0)


def prepare():
    assert len(endpoints) == len(set(endpoints)) == 64 and len(links) == 288
    shutil.copyfile(profile, root / 'inputs/profile.json')
    top = {'id': 'target64', 'kind': 'topology', 'schema_version': 1, 'source': source, 'nodes': nodes}
    for name, gate in [('target-leaf-spine', 'fifo'), ('target-ep32', 'fifo'),
                       ('burst-fifo', 'fifo'), ('burst-slo', 'slo')]:
        directory = root / 'inputs' / name
        shutil.copytree(base / 'inputs/scenarios' / f'm-burst-fixed-{gate}', directory)
        if name.startswith('burst'):
            continue
        deployment = read(directory / 'deployment.json')
        deployment['instances'] = [
            {'id': f'{role}0', 'role': full_role, 'model': 'tiny', 'topology': 'target64',
             'parallel': {'ep': 32, 'tp': 1, 'pp': 1, 'dp': 1},
             'placement': [{'node': f'{role}{leaf}', 'gpus': list(range(8))} for leaf in range(4)]}
            for role, full_role in (('p', 'prefill'), ('d', 'decode'))]
        assert [sum(len(n['gpus']) for n in i['placement']) for i in deployment['instances']] == [32, 32]
        write(directory / 'deployment.json', deployment)
        if name == 'target-leaf-spine':
            write(directory / 'topology.json', dict(top, switches=switches, links=links))
        else:
            # Isolate the EP check with GPU-only links accepted by the current topology schema.
            direct = [{'src': f'p{leaf}/gpu{gpu}', 'dst': f'd{leaf}/gpu{gpu}',
                       'bandwidth_gbps': 400, 'latency_us': 1.0}
                      for leaf in range(4) for gpu in range(8)]
            write(directory / 'topology.json', dict(top, links=direct))


def check_target(name, expected):
    result = run(name, root / 'inputs' / name)
    assert result.returncode != 0, f'{name} unexpectedly ran'
    try:
        load_scenario(root / 'inputs' / name / 'scenario.json', stage='L')
    except SimulationError as exc:
        diagnostics = exc.as_dict()['diagnostics']
    else:
        raise AssertionError(f'{name}: loader accepted a blocked input')
    write(root / 'logs' / f'{name}-diagnostics.json', diagnostics)
    messages = [str(diagnostic) for diagnostic in diagnostics]
    for fragments in expected:
        assert any(all(fragment in msg for fragment in fragments) for msg in messages), fragments
    assert not (results / name / 'run_summary.json').is_file()
    return {'attempted': True, 'blocked_before_request_execution': True,
            'diagnostics': [diagnostic for diagnostic, msg in zip(diagnostics, messages) if
                            any(all(fragment in msg for fragment in fragments) for fragments in expected)][:8],
            'diagnostics_total': len(diagnostics), 'requests_executed': 0}


def check_burst(name, gate):
    directory = root / 'inputs' / name
    mode = read(directory / 'policy.json')['kv_gate']['mode']
    assert mode == gate
    run_result = run(name, directory)
    assert run_result.returncode == 0, run_result.stdout[-2600:]
    out = read(results / name / 'run_summary.json')
    assert out['complete'] and out['requests'] == out['finished'] == len(out['requests_detail']) == 3
    assert not out['violations'] and not out['ledger']['invariant_problems'] and not out['rejected']
    assert out['ledger']['totals']['occupied_bytes'] == out['ledger']['totals']['reserved_bytes'] == 0
    assert out['engine']['submitted'] == out['engine']['completed'] > 0
    assert len(out['gate']['decisions']) > 0 and out['prediction']['samples'] > 0 and out['tokens'] == 9
    workload = read(directory / 'workload.json')
    requests = {x['id']: x for x in workload['requests']}
    slos = {row['id']: row for row in (read(path) for path in directory.glob('slo-*.json'))}
    samples = []
    for row in out['requests_detail']:
        assert row['state'] == 'finished'
        times = row['token_ns']
        req = requests[row['id']]
        assert len(times) == req['max_output_tokens']
        slo = slos[req.get('slo', workload.get('slo'))]
        ttft = times[0] - row['arrival_ns']
        itls = [b - a for a, b in zip(times, times[1:])]
        assert ttft >= 0 and min(itls) > 0
        meets = ttft <= round(slo['ttft_ms'] * 1e6) and max(itls) <= round(slo['itl_ms'] * 1e6)
        samples.append({'request': row['id'], 'ttft_ns': ttft, 'handoff_ns': itls[0],
                        'max_later_itl_ns': max(itls[1:], default=None), 'slo_met': meets})
    old = read(base / 'results' / f'm-burst-fixed-{gate}' / 'run_summary.json')
    assert {r['id']: r['token_ns'] for r in old['requests_detail']} == {
        r['id']: r['token_ns'] for r in out['requests_detail']}
    return {'requests_finished': 3, 'tokens': 9, 'gate': gate, 'gate_decisions': len(out['gate']['decisions']),
            'flows_completed': out['engine']['completed'], 'prediction_samples': out['prediction']['samples'],
            'slo_met': sum(r['slo_met'] for r in samples), 'simulated_ns': out['simulated_time_ns'], 'requests': samples}


def network(flows, expected_times, expected_port_flows, *, cross_leaf_flows=1):
    device = {name: index for index, name in enumerate(endpoints + switches)}
    finishes = {}
    with FlowEngine(build / 'simai_flowsim/libflowsim_bridge.so', device_count=len(device),
                    npu_count=len(endpoints), completion_sink=finishes.__setitem__) as engine:
        for link in links:
            engine.add_link(device[link['src']], device[link['dst']], bandwidth_gbps=link['bandwidth_gbps'],
                            latency_us=link['latency_us'], bidirectional=False)
        engine.start()
        for flow_id, src, dst in flows:
            engine.submit_flow(flow_id, device[src], device[dst], 5_000_000)
        engine.advance_to_ns(4000)
        port = engine.observe_link(device['p0/gpu0'], device['leaf0'])
        assert port['active_flows'] == expected_port_flows, port
        spine = [engine.observe_link(device['leaf0'], device[f'spine{i}'])['active_flows'] for i in range(4)]
        assert sum(spine) == cross_leaf_flows, spine
        engine.advance_to_ns(250_000)
        stats = engine.stats()
        assert stats['submitted'] == stats['completed'] == stats['callbacks'] == len(flows), stats
        assert stats['outstanding'] == 0 and not engine.ledger.duplicates
    assert set(finishes) == set(expected_times)
    assert all(abs(finishes[i] - expected_times[i]) <= 1 for i in finishes), (finishes, expected_times)
    return {'flows_completed': len(flows), 'completion_ns': finishes, 'expected_ns': expected_times,
            'flights_at_p0_gpu0_egress': port, 'active_by_spine_at_4000ns': spine}


def main():
    prepare()
    native = [build / 'simai_flowsim' / name for name in ('libflowsim_bridge.so', 'libsimccl_plan.so')]
    config_hashes = {str(p.relative_to(root)): sha(p) for p in sorted((root / 'inputs').rglob('*.json'))}
    source_paths = list(Path('src/inference_sim').rglob('*.py'))
    source_paths.extend(Path('astra-sim-alibabacloud/astra-sim/network_frontend/flowsim').rglob('*'))
    source_paths.extend(Path('astra-sim-alibabacloud/build/simai_flowsim').rglob('*'))
    source_hashes = {str(p): sha(p) for p in sorted(source_paths) if p.is_file() and p.suffix in
                     {'.py', '.cc', '.h', '.cpp', '.hh', '.hpp', '.txt', '.cmake'}}
    write(root / 'source_manifest.json', source_hashes)
    meta = {'started_at': datetime.now().astimezone().isoformat(), 'purpose': '64 GPU EP32 target acceptance boundary, native Leaf-Spine contention and supported FIFO/SLO regression',
            'hostname': socket.gethostname(), 'python': sys.executable, 'version': sys.version,
            'head': git('rev-parse', 'HEAD').decode().strip(),
            'submodules': git('submodule', 'status', '--recursive').decode().splitlines(),
            'tracked_diff_sha256': hashlib.sha256(git('diff', '--binary', 'HEAD')).hexdigest(),
            'native_libraries': {str(p): sha(p) for p in native}, 'build_origin': str(build),
            'config_hashes': config_hashes, 'script_sha256': sha(root / 'scripts/test.py'),
            'source_manifest_sha256': sha(root / 'source_manifest.json'), 'commands': command_results,
            'runner': '/home/s223/miniconda3/bin/conda run -n simai --no-capture-output python -u scripts/test.py <absolute run directory>',
            'environment': {'TZ': 'Asia/Shanghai', 'PYTHONPATH': str(Path('src').resolve()),
                            'PYTHONDONTWRITEBYTECODE': '1', 'SIMAI_DUMP_DETAILED_FLOWS': '0'}}
    ep_flow = (1, 'p0/gpu0', 'p1/gpu0')
    shared_kv = (2, 'p0/gpu0', 'd0/gpu0')
    independent_kv = (2, 'p0/gpu1', 'd0/gpu1')
    tests = [
        ('target-leaf-spine', lambda: check_target('target-leaf-spine', (('CONFIG_INVALID_DOCUMENT', 'topology.switches', 'unknown field'),
                                             ('CONFIG_UNRESOLVED_REFERENCE', 'leaf0')))),
        ('target-ep32', lambda: check_target('target-ep32', (('CONFIG_UNSUPPORTED_FEATURE', 'ep=32 > 1', 'deployment.instance.p0.parallel.ep'),
                                         ('CONFIG_UNSUPPORTED_FEATURE', 'ep=32 > 1', 'deployment.instance.d0.parallel.ep')))),
        ('native-cross-leaf', lambda: network([ep_flow], {1: 103000}, 1)),
        ('native-shared-egress', lambda: network([ep_flow, shared_kv], {1: 201000, 2: 199000}, 2)),
        ('native-independent-egress', lambda: network([ep_flow, independent_kv], {1: 103000, 2: 101000}, 1)),
        ('native-four-cross-leaf', lambda: network(
            [(i + 1, f'p0/gpu{i}', f'p1/gpu{i}') for i in range(4)],
            {i + 1: 103000 for i in range(4)}, 1, cross_leaf_flows=4)),
        ('burst-fifo', lambda: check_burst('burst-fifo', 'fifo')),
        ('burst-slo', lambda: check_burst('burst-slo', 'slo')),
    ]
    rows = []
    for name, test in tests:
        started = perf_counter_ns()
        try:
            row = {'name': name, 'status': 'passed', 'result': test()}
        except Exception:
            print(traceback.format_exc(), flush=True)
            row = {'name': name, 'status': 'failed', 'error': traceback.format_exc()}
        row['wall_ns'] = perf_counter_ns() - started
        rows.append(row)
        print(name, row['status'], flush=True)
    fifo = root / 'inputs/burst-fifo'
    slo = root / 'inputs/burst-slo'
    for name in ('model.json', 'topology.json', 'deployment.json', 'workload.json', 'slo-tight.json', 'slo-loose.json'):
        assert sha(fifo / name) == sha(slo / name), name
    left, right = read(fifo / 'policy.json'), read(slo / 'policy.json')
    assert left['kv_gate'].pop('mode') == 'fifo' and right['kv_gate'].pop('mode') == 'slo'
    assert left == right
    assert read(fifo / 'scenario.json')['bindings'] == read(slo / 'scenario.json')['bindings']
    counts = Counter(row['status'] for row in rows)
    exit_code = int(bool(counts['failed']))
    meta['finished_at'] = datetime.now().astimezone().isoformat()
    meta['runner_exit'] = exit_code
    meta['previous_attempt'] = '2026-11-18_11-41-32'
    write(root / 'meta.json', meta)
    write(root / 'summary.json', {'run': root.name, 'planned': len(tests), 'executed': len(rows),
                                'passed': counts['passed'], 'failed': counts['failed'],
                                'skipped': 0, 'unexecuted': len(tests) - len(rows), 'exit_code': exit_code,
                                'target_64gpu_end_to_end': 'blocked' if all(r['status'] == 'passed' for r in rows[:2])
                                else 'check failed; inspect logs', 'tests': rows})
    return exit_code


raise SystemExit(main())
