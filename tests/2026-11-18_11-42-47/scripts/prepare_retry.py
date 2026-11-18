from pathlib import Path
import sys

previous, current = map(Path, sys.argv[1:])
code = previous.read_text()
code = code.replace('from inference_sim.bridge.engine import FlowEngine', '''from inference_sim.bridge.engine import FlowEngine
from inference_sim.config import load_scenario
from inference_sim.contracts import SimulationError''')
code = code.replace('''    for diagnostic in expected:
        assert diagnostic in result.stdout, (diagnostic, result.stdout[:2600])
    assert not (results / name / 'run_summary.json').is_file()
    return {'attempted': True, 'blocked_before_request_execution': True,
            'diagnostics': [line.strip() for line in result.stdout.splitlines() if
                            any(d in line for d in expected)] [:12], 'requests_executed': 0}''', '''    try:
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
            'diagnostics_total': len(diagnostics), 'requests_executed': 0}''')
code = code.replace('engine.ledger.duplicates()', 'engine.ledger.duplicates')
code = code.replace('def network(flows, expected_times, expected_port_flows):',
                    'def network(flows, expected_times, expected_port_flows, *, cross_leaf_flows=1):')
code = code.replace('assert sum(spine) == 1 and max(spine) == 1, spine', 'assert sum(spine) == cross_leaf_flows, spine')
code = code.replace('''('CONFIG_UNRESOLVED_REFERENCE', 'leaf0')''',
                    '''(('CONFIG_INVALID_DOCUMENT', 'topology.switches', 'unknown field'),
                                             ('CONFIG_UNRESOLVED_REFERENCE', 'leaf0'))''')
code = code.replace('''('parallel.ep', 'ep=32 > 1', 'deployment.instance.p0', 'deployment.instance.d0')''',
                    '''(('CONFIG_UNSUPPORTED_FEATURE', 'ep=32 > 1', 'deployment.instance.p0.parallel.ep'),
                                         ('CONFIG_UNSUPPORTED_FEATURE', 'ep=32 > 1', 'deployment.instance.d0.parallel.ep'))''')
code = code.replace("        ('burst-fifo', lambda:", '''        ('native-four-cross-leaf', lambda: network(
            [(i + 1, f'p0/gpu{i}', f'p1/gpu{i}') for i in range(4)],
            {i + 1: 103000 for i in range(4)}, 1, cross_leaf_flows=4)),
        ('burst-fifo', lambda:''')
code = code.replace('    counts = Counter', '''    fifo = root / 'inputs/burst-fifo'
    slo = root / 'inputs/burst-slo'
    for name in ('model.json', 'topology.json', 'deployment.json', 'workload.json', 'slo-tight.json', 'slo-loose.json'):
        assert sha(fifo / name) == sha(slo / name), name
    left, right = read(fifo / 'policy.json'), read(slo / 'policy.json')
    assert left['kv_gate'].pop('mode') == 'fifo' and right['kv_gate'].pop('mode') == 'slo'
    assert left == right
    assert read(fifo / 'scenario.json')['bindings'] == read(slo / 'scenario.json')['bindings']
    counts = Counter''')
code = code.replace("meta['runner_exit'] = exit_code", "meta['runner_exit'] = exit_code\n    meta['previous_attempt'] = '2026-11-18_11-41-32'")
assert 'diagnostics_total' in code and 'native-four-cross-leaf' in code and 'engine.ledger.duplicates()' not in code
current.write_text(code)
