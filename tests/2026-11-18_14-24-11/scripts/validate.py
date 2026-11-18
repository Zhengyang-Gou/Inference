"""Verify the registered Qwen3 MoE dimensions and the 64-GPU request path."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys
import subprocess
from time import perf_counter
import traceback

from inference_sim.cluster import build_layout
from inference_sim.config import load_document, load_scenario
from inference_sim.contracts import SimulationError
from inference_sim.kv import KvGeometry
from inference_sim.execution import load_compute_profile
from inference_sim.execution.experts import attention_rank
from vidur.config.model_config import BaseModelConfig

root = Path(sys.argv[1])
sim = Path.cwd()
inputs = root / 'inputs'
scenario_path = inputs / 'configs/scenarios/qwen3-235b-64gpu-ready.json'
profile_path = inputs / 'profiles/compute/qwen3-235b-a5000-bf16.json'
native = sim / 'tests/2026-11-18_12-00-53/build/flowsim'
started = datetime.now().astimezone().isoformat()


def read(path):
    return json.loads(path.read_text())


def write(path, doc):
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def model_fit():
    bundle = load_scenario(scenario_path, stage='M')
    model = bundle.model('qwen3-235b-a22b')
    vidur = BaseModelConfig.create_from_name('qwen3-moe-235B')
    official = read(inputs / 'vidur-alibabacloud/data/hf_configs/qwen3-235B-A22B_config.json')
    fields = {
        'num_layers': 'num_hidden_layers',
        'hidden_size': 'hidden_size',
        'num_attention_heads': 'num_attention_heads',
        'num_kv_heads': 'num_key_value_heads',
        'head_dim': 'head_dim',
        'max_context_tokens': 'max_position_embeddings',
        'vocab_size': 'vocab_size',
    }
    for ours, theirs in fields.items():
        assert getattr(model, ours) == getattr(vidur, theirs) == official[theirs], ours
    assert model.dtype == model.kv_dtype == 'bf16' and vidur.torch_dtype == official['torch_dtype'] == 'bfloat16'
    assert model.moe.experts == vidur.num_experts == official['num_experts'] == 128
    assert model.moe.top_k == vidur.num_experts_per_tok == official['num_experts_per_tok'] == 8
    assert not vidur.mlp_only_layers and vidur.decoder_sparse_step == 1
    assert model.moe.layers == tuple(range(94))
    assert model.to_document()['query_projection_size'] == 8192
    assert load_document(model.to_document()).to_document() == model.to_document()
    geom = KvGeometry.from_model(model, shards=1)
    assert geom.bytes_per_token_layer_shard == 2048
    assert geom.layer_shard_bytes(1024) == 2 * 2**20
    assert geom.layer_shard_bytes(16384) == 32 * 2**20
    layout = build_layout(bundle)
    assert len(layout.gpu_owner) == 64 and len(layout.switches) == 16
    assert {m.role for m in layout.instances.values()} == {'prefill', 'decode'}
    assert all((m.tp, m.pp, m.ep, m.dp) == (1, 1, 32, 32) for m in layout.instances.values())
    assert not layout.verify_invariants()
    assert all(m.shared_attention_ep and m.world == 32 for m in layout.instances.values())
    for ident in ('p0', 'd0'):
        dp = layout.domain(f'{ident}/dp/attention')
        ep = layout.domain(f'{ident}/ep/all')
        assert dp.members == ep.members and len(dp.members) == 32
        assert all((rank.dp, rank.ep) == (index, index)
                   for index, rank in enumerate(layout.instance_ranks(ident)))
    assert not bundle.slos and bundle.active_policy.kv_gate_mode == 'ready'
    return {'vidur_class': type(vidur).__name__, 'model': model.id, 'layers': model.num_layers,
            'experts': model.moe.experts, 'top_k': model.moe.top_k,
            'bytes_per_token_per_layer': geom.bytes_per_token_layer_shard,
            **{ours: getattr(model, ours) for ours in fields}}


def schema_guards():
    source = inputs / 'configs/models/qwen3-235b-a22b.json'
    diagnostics = []
    for explicit, path_end in [(None, '.hidden_size'), (4096, '.query_projection_size')]:
        raw = read(source)
        if explicit is None:
            raw.pop('query_projection_size')
        else:
            raw['query_projection_size'] = explicit
        try:
            load_document(raw)
        except SimulationError as exc:
            assert any(d.path.endswith(path_end) and d.code.value == 'CONFIG_OUT_OF_RANGE'
                       for d in exc.diagnostics)
            diagnostics.extend({'path': d.path, 'code': d.code.value} for d in exc.diagnostics)
        else:
            raise AssertionError(f'inconsistent projection accepted: {explicit}')
    legacy_document = read(inputs / 'configs/models/synthetic-moe-128experts.json')
    assert load_document(legacy_document).to_document() == legacy_document
    return {'negative_cases': diagnostics, 'legacy_roundtrip': True}


def simulate(mode):
    target = root / 'results' / mode
    command = [sys.executable, '-m', 'inference_sim', 'run', '--stage', 'M',
               '--scenario', str(scenario_path), '--run-dir', str(target),
               '--build-dir', str(native)]
    if mode == 'prefill_done':
        command.append('--kv-after-prefill')
    start = perf_counter()
    case = {'name': mode, 'status': 'failed', 'argv': command}
    try:
        with (root / 'logs' / f'{mode}.log').open('w') as log:
            proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=240)
        case['exit_code'] = proc.returncode
        case['wall_s'] = perf_counter() - start
        assert proc.returncode == 0
        summary = read(target / 'run_summary.json')
        engine, ledger = summary['engine'], summary['ledger']
        assert summary['complete'] and summary['requests'] == summary['finished'] == 3
        assert summary['tokens'] == 18 and not any(summary[k] for k in (
            'cancelled_or_timed_out', 'incomplete', 'rejected', 'violations'))
        assert not {'gate', 'prediction', 'kv_scheduler'} & summary.keys()
        assert engine['submitted'] == engine['completed'] == engine['callbacks'] > 0
        assert engine['outstanding'] == engine['aborted'] == engine['failed_submits'] == 0
        assert ledger['totals']['occupied_bytes'] == ledger['totals']['reserved_bytes'] == 0
        assert not ledger['invariant_problems']
        snap = read(target / 'config_snapshot.json')
        assert snap['kv_transfer_timing'] == mode
        assert snap['profile'] == read(profile_path)
        audit_compute(target)
        assert not snap['scenario']['documents']['slos']
        assert snap['geometry']['head_dim'] == 128
        records = {r['request']: r for r in read(target / 'requests.json')['requests']}
        starts = {key: [] for key in records}
        arrivals = {key: {} for key in records}
        with (target / 'results/event_log.jsonl').open() as log:
            for line in log:
                e = json.loads(line)
                if e['kind'] == 'kv_transfer_start':
                    starts[e['request']].append(e)
                elif e['kind'] == 'kv_transfer_complete':
                    layer = e['payload']['layer']
                    assert layer not in arrivals[e['request']]
                    arrivals[e['request']][layer] = e['sim_time_ns']
        kv_bytes = 0
        per_request = []
        layers = list(range(94))
        for key, r in records.items():
            sends = starts[key]
            done = arrivals[key]
            amount = r['prompt_tokens'] * 2048
            assert sorted(done) == layers and max(done.values()) == r['decode_start_ns']
            assert all(not e['payload']['gated'] for e in sends)
            assert not any(t < r['prefill_done_ns'] for t in (r['token_ns'][0], r['decode_start_ns']))
            if mode == 'prefill_done':
                assert len(sends) == 1 and sends[0]['payload']['layers'] == layers
                assert sends[0]['payload']['bytes'] == 94 * amount
                assert sends[0]['sim_time_ns'] == r['prefill_done_ns'] and len(set(done.values())) == 1
            else:
                assert [e['payload']['layer'] for e in sends] == layers
                assert all(e['payload']['bytes'] == amount for e in sends)
                assert all(e['sim_time_ns'] < r['prefill_done_ns'] for e in sends[:-1])
                assert sends[-1]['sim_time_ns'] == r['prefill_done_ns']
            kv_bytes += sum(e['payload']['bytes'] for e in sends)
            per_request.append({
                'id': r['id'], 'prompt_tokens': r['prompt_tokens'],
                'ttft_ns': r['ttft_ns'], 'first_itl_ns': r['inter_token_ns'][0],
                'kv_transfers': len(sends), 'kv_bytes': 94 * amount,
            })
        exchanges = read(target / 'results/expert_exchanges.json')
        assert len(exchanges) == 2 * 94 * 18
        assert all(e['state'] == 'done' and e['completed_flows'] == e['expected_flows'] for e in exchanges)
        assert engine['completed'] == sum(e['completed_flows'] for e in exchanges) + sum(map(len, starts.values()))
        case.update(status='passed', simulated_ns=summary['simulated_time_ns'], requests=3, tokens=18,
                    ep_exchanges=len(exchanges), flows=engine['completed'], network_bytes=engine['bytes_submitted'],
                    kv_bytes=kv_bytes, per_request=per_request)
    except Exception:
        case['error'] = traceback.format_exc()
    return case



def audit_compute(target):
    execution = read(target / 'results/execution.json')
    profile = load_compute_profile(read(profile_path))
    verified = 0
    for instance in execution.values():
        plans = {p['batch']['id']: p for p in instance['plans']}
        graph = {s['id']: s for p in plans.values() for s in p['segments']}
        intervals = [[] for _ in range(32)]
        by_id = {r['id']: r for r in read(target / 'requests.json')['requests']}
        for s in instance['segments']:
            kind = s['kind']
            if kind not in ('attention', 'mlp'):
                continue
            batch = plans[s['batch']]['batch']
            if kind == 'attention':
                ranks = [batch.get('attention_rank', 0)]
                expected = profile.segment_ns('attention', batch['tokens'], phase=batch['phase'],
                                              context_tokens=batch.get('context_tokens'))
                if batch['phase'] == 'decode':
                    request = batch['id'].rsplit('/', 1)[0]
                    step = int(batch['id'].rsplit('/d', 1)[1])
                    assert batch['context_tokens'] == by_id[request]['prompt_tokens'] + step
            else:
                counts = graph[s['segment']]['expert_tokens_by_rank']
                ranks = [i for i, n in enumerate(counts) if n]
                expected = profile.segment_ns('mlp', max(counts))
            assert s['duration_ns'] == s['compute_ns'] == expected
            for rank in ranks:
                intervals[rank].append((s['start_ns'], s['end_ns']))
            verified += 1
        for row in intervals:
            row.sort()
            assert all(end <= start for (_, end), (start, _) in zip(row, row[1:]))
    return execution, verified


def concurrent_attention():
    config = inputs / 'configs'
    scenario = read(scenario_path)
    workload = read(config / 'workloads/moe64-contention-ready.json')
    identifiers = [next(f'parallel-{n}' for n in range(1000) if attention_rank(f'parallel-{n}',32) == rank)
                   for rank in (0, 1)]
    workload['id'] = 'dp32-concurrent-requests'
    workload['requests'] = [dict(id=id_, arrival=0, prompt_tokens=1024, max_output_tokens=3)
                            for id_ in identifiers]
    write(config / 'workloads/dp32-concurrent-requests.json', workload)
    scenario['id'] = 'dp32-concurrent-attention'
    scenario['workload'] = workload['id']
    scenario['includes'] = ['../workloads/dp32-concurrent-requests.json'
                            if item.endswith('moe64-contention-ready.json') else item
                            for item in scenario['includes']]
    scenario['bindings'] = [dict(request=id_, prefill_instance='p0', decode_instance='d0')
                            for id_ in identifiers]
    case_path = config / 'scenarios/dp32-concurrent-attention.json'
    write(case_path, scenario)
    target = root / 'results/attention-overlap'
    argv = [sys.executable, '-m', 'inference_sim', 'run', '--stage', 'M', '--scenario', str(case_path),
            '--run-dir', str(target), '--build-dir', str(native), '--predict']
    with (root / 'logs/attention-overlap.log').open('w') as output:
        result = subprocess.run(argv, stdout=output, stderr=subprocess.STDOUT, timeout=120)
    assert result.returncode == 0
    logs, audited = audit_compute(target)
    attn = [s for s in logs['p0']['segments'] if s['kind'] == 'attention' and s['layer'] == 0]
    assert len(attn) == 2 and {s['start_ns'] for s in attn} == {0}
    summary = read(target / 'run_summary.json')
    assert summary['finished'] == 2 and summary['tokens'] == 6 and not summary['violations']
    assert summary['prediction']['max_abs_error_ns'] == 0
    return {'argv': argv, 'first_attention_start_ns': [s['start_ns'] for s in attn], 'audited_segments': audited}


def invalid_inputs():
    deployment = read(inputs / 'configs/deployments/pd-ep32-64gpu-qwen3-235b.json')
    deployment['instances'][0]['parallel']['dp'] = 16
    try:
        load_document(deployment)
    except SimulationError as error:
        assert any('shared attention and expert ranks require TP=PP=1 and DP=EP' in d.message
                   for d in error.diagnostics)
    else:
        raise AssertionError('mismatched shared ranks were accepted')
    profile = load_compute_profile(read(profile_path))
    try:
        profile.segment_ns('attention', 1, phase='decode', context_tokens=10**8)
    except SimulationError as error:
        assert 'outside the measured range' in str(error)
    else:
        raise AssertionError('unmeasured context was silently extrapolated')
    assert profile.to_document() == read(profile_path)
    return {'shape_rejected': True, 'out_of_range_context_rejected': True}

cases = []
for name, verify in [('registered-model', model_fit), ('projection-schema', schema_guards),
                     ('attention-overlap', concurrent_attention), ('invalid-inputs', invalid_inputs)]:
    try:
        case = {'name': name, 'status': 'passed', 'details': verify()}
    except Exception:
        case = {'name': name, 'status': 'failed', 'error': traceback.format_exc()}
    if name == 'attention-overlap' and case['status'] == 'passed':
        case['argv'] = case['details']['argv']
        case['exit_code'] = 0
    cases.append(case)
    print(name, case['status'], case.get('error', ''), flush=True)
with ThreadPoolExecutor(max_workers=2) as executor:
    modes = list(executor.map(simulate, ['layer_ready', 'prefill_done']))
for mode in modes:
    cases.append(mode)
    print(mode['name'], mode['status'], mode.get('error', ''), flush=True)
try:
    left, right = modes
    assert left['status'] == right['status'] == 'passed'
    assert left['kv_bytes'] == right['kv_bytes'] == 94 * 2048 * (1024 + 2 * 16384)
    assert left['network_bytes'] == right['network_bytes'] and left['flows'] - right['flows'] == 3 * 93
    cases.append({'name': 'equal-bytes', 'status': 'passed'})
except Exception:
    cases.append({'name': 'equal-bytes', 'status': 'failed', 'error': traceback.format_exc()})
passed = sum(case['status'] == 'passed' for case in cases)
commands = [case['argv'] for case in cases if 'argv' in case]
write(root / 'summary.json', {'planned': 7, 'executed': len(cases), 'passed': passed, 'failed': 7-passed,
                             'skipped': 0, 'unexecuted': 7-len(cases), 'cases': cases})
write(root / 'meta.json', {'purpose': 'Calibrated Qwen3 DP32 and EP32 on one shared world per P/D role',
                          'started_at': started, 'finished_at': datetime.now().astimezone().isoformat(),
                          'environment': 'simai', 'timezone': 'Asia/Shanghai', 'python': sys.executable,
                          'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                          'commands': commands, 'exit_code': int(passed != 7),
                          'libraries': {p.name: sha(p) for p in native.glob('simai_flowsim/*.so')}})
sources = [p for folder in [sim/'src/inference_sim', inputs, root/'scripts',
                             sim/'astra-sim-alibabacloud/astra-sim/network_frontend/flowsim']
           for p in folder.rglob('*') if p.suffix in ('.py','.cc','.h','.json','.yaml')]
sources.append(sim/'vidur-alibabacloud/vidur/config/model_config.py')
write(root / 'source_manifest.json', {str(p.relative_to(sim)): sha(p) for p in sorted(sources)})
raise SystemExit(int(passed != 7))
