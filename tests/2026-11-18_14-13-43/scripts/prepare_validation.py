"""Reuse the Qwen3 smoke checks and verify calibrated DP execution."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
previous = Path('tests/2026-11-18_12-57-08/scripts/verify_qwen.py').read_text()
s = previous.replace('old-unused-marker', 'old-unused-marker').replace(
    'from inference_sim.kv import KvGeometry',
    'from inference_sim.kv import KvGeometry\nfrom inference_sim.execution import load_compute_profile\nfrom inference_sim.execution.experts import attention_rank',
)
s = s.replace("profile_path = inputs / 'profiles/compute/linear-synthetic.json'",
              "profile_path = inputs / 'profiles/compute/qwen3-235b-a5000-bf16.json'")
s = s.replace("== (1, 1, 32, 1)", "== (1, 1, 32, 32)")
s = s.replace("    assert not bundle.slos", '''    assert not layout.verify_invariants()
    assert all(m.shared_attention_ep and m.world == 32 for m in layout.instances.values())
    for ident in ('p0', 'd0'):
        dp = layout.domain(f'{ident}/dp/attention')
        ep = layout.domain(f'{ident}/ep/all')
        assert dp.members == ep.members and len(dp.members) == 32
        assert all((rank.dp, rank.ep) == (index, index)
                   for index, rank in enumerate(layout.instance_ranks(ident)))
    assert not bundle.slos''')
s = s.replace("'--build-dir', str(native), '--profile', str(profile_path)]", "'--build-dir', str(native)]")
s = s.replace("        assert snap['profile']['source'] == 'synthetic'",
              """        assert snap['profile'] == read(profile_path)
        audit_compute(target)""")
point = s.index('\ncases = []\n')
s = s[:point] + '''

def audit_compute(target):
    execution = read(target / 'results/execution.json')
    profile = load_compute_profile(read(profile_path))
    verified = 0
    for instance in execution.values():
        plans = {p['batch']['id']: p for p in instance['plans']}
        graph = {s['id']: s for p in plans.values() for s in p['segments']}
        intervals = [[] for _ in range(32)]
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
                    by_id = {r['id']: r for r in read(target / 'requests.json')['requests']}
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
''' + s[point:]
s = s.replace("('registered-model', model_fit), ('projection-schema', schema_guards)",
              "('registered-model', model_fit), ('projection-schema', schema_guards),\n                     ('attention-overlap', concurrent_attention), ('invalid-inputs', invalid_inputs)")
s = s.replace("    cases.append(case)\n    print", """    if name == 'attention-overlap' and case['status'] == 'passed':
        case['argv'] = case['details']['argv']
        case['exit_code'] = 0
    cases.append(case)
    print""")
s = s.replace("'planned': 5", "'planned': 7").replace("5-passed","7-passed").replace("5-len(cases)","7-len(cases)").replace("passed != 5","passed != 7")
s = s.replace("64 GPU fixed P/D EP32 Qwen3 MoE smoke test without SLO",
              "Calibrated Qwen3 DP32 and EP32 on one shared world per P/D role")
s = s.replace("        for s in instance['segments']:", """        by_id = {r['id']: r for r in read(target / 'requests.json')['requests']}
        for s in instance['segments']:""")
s = s.replace("                    by_id = {r['id']: r for r in read(target / 'requests.json')['requests']}\n","")
(root/'scripts/validate.py').write_text(s)
