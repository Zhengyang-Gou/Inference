from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import traceback

root = Path(sys.argv[1])
started = datetime.now().astimezone().isoformat()
config = root / 'inputs/configs'
source = config / 'workloads/load-25rps.json'
workload = json.loads(source.read_text())
workload['requests'] = workload['requests'][:1]
request = workload['requests'][0]
scenario_path = config / 'scenarios/load-25rps.json'
scenario = json.loads(scenario_path.read_text())
scenario['bindings'] = scenario['bindings'][:1]
scenario_path.write_text(json.dumps(scenario))
common = [sys.executable, '-m', 'inference_sim', 'run', '--stage', 'M',
          '--scenario', str(scenario_path), '--kv-after-prefill', '--profile',
          str(root / 'inputs/profile.json'), '--build-dir',
          str(Path('tests/2026-11-18_12-00-53/build/flowsim').resolve())]
cases = []
commands = []
for name, tokens, flags, code, expected_flows in [
    ('predict', 3, ['--predict'], 0, 1),
    ('single_token', 1, [], 0, 0),
    ('timeout_before_handoff', 3, ['--request-timeout-ns', '800000'], 4, 0),
    ('timeout_in_handoff', 3, ['--request-timeout-ns', '1590000'], 4, 1),
    ('gate_rejected', 3, ['--gate-window-ns', '100000'], 1, None),
]:
    target = root / 'results' / name
    run_workload = target / 'workload.json'
    target.mkdir()
    request['max_output_tokens'] = tokens
    run_workload.write_text(json.dumps(workload))
    scenario['includes'] = [str(run_workload) if p.startswith('../workloads/') or p.endswith('/workload.json')
                            else p for p in scenario['includes']]
    case_scenario = config / 'scenarios' / f'{name}.json'
    case_scenario.write_text(json.dumps(scenario))
    args = [str(case_scenario) if arg == str(scenario_path) else arg for arg in common]
    args += ['--run-dir', str(target), *flags]
    log = root / 'logs' / f'{name}.log'
    with log.open('w') as output:
        result = subprocess.run(args, stdout=output, stderr=subprocess.STDOUT, timeout=45)
    commands.append({'argv': args, 'exit_code': result.returncode})
    entry = {'name': name, 'status': 'failed'}
    try:
        assert result.returncode == code, log.read_text()
        if name == 'gate_rejected':
            assert 'requires ready mode without a KV gate' in log.read_text()
        else:
            summary = json.loads((target / 'run_summary.json').read_text())
            events = [json.loads(line) for line in (target / 'results/event_log.jsonl').read_text().splitlines()]
            starts = [event for event in events if event['kind'] == 'kv_transfer_start']
            assert len(starts) == expected_flows, starts
            assert not summary['violations'] and not summary['ledger']['invariant_problems']
            ledger = summary['ledger']['totals']
            assert ledger['reserved_bytes'] == ledger['occupied_bytes'] == 0, ledger
            assert summary['engine']['outstanding'] == 0
            if name == 'predict':
                assert summary['finished'] == 1 and summary['prediction']['max_abs_error_ns'] == 0
            elif name == 'single_token':
                assert summary['finished'] == summary['tokens'] == 1
            else:
                assert summary['cancelled_or_timed_out'] == [request['id']]
                assert not any(event['kind'] == 'kv_transfer_complete' for event in events)
        entry['status'] = 'passed'
    except Exception:
        entry['error'] = traceback.format_exc()
    cases.append(entry)
    print(name,entry['status'],entry.get('error',''),flush=True)

passed = sum(case['status'] == 'passed' for case in cases)
exit_code = int(passed != len(cases))
for path, value in [
    ('summary.json', {'planned': 5, 'executed': len(cases), 'passed': passed,
                      'failed': len(cases)-passed, 'skipped': 0, 'unexecuted': 5-len(cases), 'cases': cases}),
    ('meta.json', {'purpose': 'whole-prefill KV mode boundary checks', 'started_at': started,
                   'finished_at': datetime.now().astimezone().isoformat(), 'environment': sys.executable,
                   'exit_code': exit_code, 'commands': commands,
                   'head': subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                   'source_sha256': {str(p): sha256(p.read_bytes()).hexdigest() for p in
                                     Path('src/inference_sim').rglob('*.py')}}),
]:
    (root / path).write_text(json.dumps(value, indent=2) + '\n')
raise SystemExit(exit_code)
