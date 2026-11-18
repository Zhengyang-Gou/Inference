from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns
import traceback

from inference_sim.bridge import FlowEngine, load_default_library
from inference_sim.cluster import build_layout
from inference_sim.config import load_scenario
from inference_sim.contracts import SimulationError
from inference_sim.network import NetworkObserver
from inference_sim.prediction.shadow_engine import ShadowFlowEngine

root = Path(sys.argv[1])
build_dir = Path('tests/2026-11-18_12-00-53/build/flowsim').absolute()
config = root / 'inputs/configs'


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def git(*args):
    return subprocess.check_output(['git', *args]).decode().strip()


checks = []
def check(name, value):
    if not value:
        raise AssertionError(name)
    checks.append(name)


fifo_bundle = load_scenario(config / 'scenarios/moe64-fifo.json', stage='M')
layout = build_layout(fifo_bundle)
devices = layout.fabric.devices
links = layout.fabric.links
run_results = {}
commands = {}


def layout_test():
    check('64 GPUs and 16 switches', len(layout.gpu_owner) == 64 and len(devices) == 80)
    check('288 distinct directed links', len(links) == 288)
    check('64 independent memory domains', len(layout.memory_domains) == 64)
    for role in ('p', 'd'):
        domain = layout.domain(f'{role}0/ep/dp0-pp0-tp0')
        check(f'{role}: ep32 reachable', domain.reachable and len(domain.members) == 32)
        for rank in range(32):
            check(f'{role}/rank{rank}: identity', layout.ranks[domain.members[rank]].gpu.value == f'{role}{rank // 8}/gpu{rank % 8}')
    a=read(config/'policies/ep32-fifo.json'); b=read(config/'policies/ep32-slo.json')
    check('policies differ only by gate mode',dict(a,id=b['id'],kv_gate=dict(a['kv_gate'],mode='slo'))==b)
    a=read(config/'scenarios/moe64-fifo.json'); b=read(config/'scenarios/moe64-slo.json')
    check('scenarios differ only by policy',dict(a,id=b['id'],includes=a['includes'][:-1]+b['includes'][-1:],policy=b['policy'])==b)
    for rank in range(32):
        leaf, gpu = divmod(rank, 8)
        left, right = f'p{leaf}/gpu{gpu}', f'd{leaf}/gpu{gpu}'
        check(f'{rank}: two-hop KV', layout.fabric.hops(left, right) == ((left,f'leaf{leaf}'),(f'leaf{leaf}',right)))
    config_scenario = config / 'scenarios/moe64-fifo.json'
    bad = config_scenario.with_name('moe64-legacy-rejection.json')
    write(bad, dict(read(config_scenario), stage='L'))
    try:
        load_scenario(bad, stage='L')
    except SimulationError as exc:
        check('legacy rejects switches and EP', any(d.path == 'topology.switches' for d in exc.diagnostics)
              and sum(d.path.endswith('.parallel.ep') for d in exc.diagnostics) == 2)
    else:
        raise AssertionError('L must refuse an M-only input')
    return {'gpus':64, 'ep_groups':2, 'physical_switches':16,'directed_links':288}


def bridge_test():
    findings = {}
    for mode in ('native','shadow'):
        dims = {'device_count':len(devices), 'npu_count':64}
        engine = FlowEngine(load_default_library(build_dir), **dims) if mode == 'native' else ShadowFlowEngine(**dims)
        try:
            layout.fabric.start(engine)
            arrivals = {}
            engine.set_completion_sink(arrivals.__setitem__)
            for gpu in range(4):
                engine.submit_flow(gpu + 1, devices[f'p0/gpu{gpu}'], devices[f'p1/gpu{gpu}'], 5_000_000)
            engine.submit_flow(5, devices['p0/gpu0'], devices['d0/gpu0'], 5_000_000)
            engine.advance_to_ns(4000)
            observer = NetworkObserver(engine,layout)
            active = [observer.observe('leaf0',f'spine{i}').active_flows for i in range(4)]
            check(f'{mode}: four Spine ports each active', active == [1,1,1,1])
            check(f'{mode}: contested shared GPU egress', observer.observe('p0/gpu0','leaf0').active_flows == 2)
            engine.advance_to_ns(250000)
            check(f'{mode}: last flow and all callbacks', not engine.stats()['outstanding'] and len(arrivals) == 5)
            check(f'{mode}: analytically expected finish ns', arrivals == {1:201000,2:103000,3:103000,4:103000,5:199000})
            findings[mode] = {'active_by_spine':active, 'finish_ns':arrivals}
        finally:
            engine.destroy()
    check('native and shadow equivalence on multi-hop contention', findings['native'] == findings['shadow'])
    return findings


def verify_run(mode):
    target = root/'results'/mode
    args = [sys.executable,'-m','inference_sim','run','--stage','M','--scenario',str(config/f'scenarios/moe64-{mode}.json'),
            '--run-dir',str(target),'--build-dir',str(build_dir),'--profile',str(root/'inputs/profile.json'),'--predict']
    before = perf_counter_ns()
    with (root/'logs'/f'{mode}.log').open('w') as log:
        p = subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,timeout=150)
    commands[mode] = {'argv':args,'exit':p.returncode,'wall_ns':perf_counter_ns()-before}
    check('CLI exit',p.returncode == 0)
    summary=read(target/'run_summary.json')
    check('requested and finished counts',summary['complete'] and summary['requests']==summary['finished']==3)
    check('actual total token count',summary['tokens']==18 and sum(len(r['token_ns']) for r in summary['requests_detail'])==18)
    check('all native flows accounted',summary['engine']['submitted']==summary['engine']['completed']==summary['engine']['callbacks'] and
          summary['engine']['outstanding']==0 and summary['engine']['failed_submits']==0)
    check('ledger has no leaked or rejected allocations', not summary['violations'] and not summary['rejected'] and
          not summary['ledger']['invariant_problems'] and summary['ledger']['totals']['occupied_bytes']==
          summary['ledger']['totals']['reserved_bytes']==0)
    exchange=read(target/'results/expert_exchanges.json')
    operations={op['id']:op for op in exchange}
    execution=read(target/'results/execution.json')
    moe=read(config/'models/synthetic-moe-128experts.json')['moe']
    phase_barriers=0
    for item in execution.values():
        traces={r['segment']:r for r in item['segments']}
        for plan in item['plans']:
            batch=plan['batch']; tokens=batch['tokens']; anchor=batch.get('attention_rank',0)
            check(f"{batch['id']} correct attention owner", anchor == int.from_bytes(sha256(batch['id'].rsplit('/',1)[0].encode()).digest()[:8],'big')%32)
            for seg in plan['segments']:
                if seg['kind'] not in ('ep_dispatch','ep_combine'):
                    continue
                phase_barriers+=1
                trace=traces[seg['id']]; op=operations[trace['operation']]
                check(f"{seg['id']}: actual network barrier", op['state']=='done' and
                      op['completed_flows']==len(op['flows']) and max(f['finish_ns'] for f in op['flows'])==trace['end_ns'])
                check(f"{seg['id']}: predecessor dependency", all(traces[d]['end_ns']<=trace['start_ns'] for d in seg['deps']))
                offset=int.from_bytes(sha256(f"{moe['seed']}/{batch['id']}/{seg['layer']}".encode()).digest()[:8],'big') % 128
                counts=[0]*32
                for token in range(tokens):
                    for expert in range(moe['top_k']):
                        counts[((offset+token*moe['top_k']+expert)%128)//4]+=1
                check(f"{seg['id']}: independent token routes", seg['expert_tokens_by_rank']==counts)
                seen=set()
                for flow in op['flows']:
                    src=int(flow['src_rank'].rsplit('r',1)[1]); dst=int(flow['dst_rank'].rsplit('r',1)[1]);
                    if op['op']=='ep_dispatch':
                        check(f'{flow["global_flow"]}: dispatch source',src==anchor); peer=dst
                    else:
                        check(f'{flow["global_flow"]}: combine destination',dst==anchor); peer=src
                    seen.add(peer)
                    check(f'{flow["global_flow"]}: activation byte count and completion',
                          flow['bytes']==counts[peer]*512 and flow['finish_ns']>flow['submit_ns'])
                check(f"{seg['id']}: exact remote destinations", seen=={i for i,c in enumerate(counts) if c and i!=anchor})
    check('P and D both execute EP',phase_barriers==len(exchange)>100 and
          len({op['group'] for op in exchange})==2)
    blocks=summary['gate']['blocks']
    check('12 layer transfers gated, done',len(blocks)==12 and all(b['state']=='done' and len(b['hops'])==2 for b in blocks))
    check('KV matched attention owners and request byte count',all(b['hops']==['p2/gpu2->leaf2','leaf2->d2/gpu2'] and
          b['bytes']==(262144 if b['request']=='short' else 4194304) for b in blocks))
    by_flow={b['id']: b for b in blocks}
    contention=[]
    dispatch=[flow for op in exchange if op['op']=='ep_dispatch' for flow in op['flows']]
    for decision in summary['gate']['decisions']:
        if decision['granted'] or decision['bottleneck']!='p2/gpu2->leaf2' or not decision['observed_in_flight']:
            continue
        event_time=decision['at_ns']
        ep_on_egress=any(f['src_gpu']=='gpu:p2/gpu2' and f['dst_gpu'].split('/')[0]!='gpu:p2' and
                        f['submit_ns']+3000<=event_time<f['finish_ns'] for f in dispatch)
        block=by_flow[decision['block']]
        if ep_on_egress and event_time<block['start_ns']:
            contention.append({'block':decision['block'],'at_ns':event_time,'start_ns':block['start_ns'],
                               'reason':decision['reason'],'port':decision['bottleneck']})
    check('gate denial attributable to active EP at the same physical port',bool(contention))
    check('prediction emits all 9 F/H/I metrics',summary['prediction']['samples']==9)
    if mode=='fifo':
        check('FIFO exact native vs shadow forecast',summary['prediction']['max_abs_error_ns']==0)
    else:
        check('SLO ordering decisions recorded',bool(summary.get('kv_scheduler',{}).get('rankings')))
    attained=sum(r['ttft_ns']<=40_000_000 and max(r['inter_token_ns'])<=10_000_000 for r in summary['requests_detail'])
    return {'requests':3,'tokens':18,'ep_exchanges':len(exchange),'ep_flows':sum(len(op['flows']) for op in exchange),
            'flows':summary['engine']['completed'],'completed_KV_blocks':len(blocks),
            'EP_blocking_witness':contention[0],'EP_blocking_events':len(contention),'SLO_attained':attained,
            'prediction_max_abs_error_ns':summary['prediction']['max_abs_error_ns'],
            'simulated_ns':summary['simulated_time_ns'],'wall_ns':commands[mode]['wall_ns']}


started = datetime.now().astimezone().isoformat()
for name, action in [('layout-and-mapping',layout_test),('network-and-routing',bridge_test),
                     ('ep32-fifo',lambda:verify_run('fifo')),('ep32-slo',lambda:verify_run('slo'))]:
    checks.clear()
    try:
        result=action()
        run_results[name]={'status':'passed','checks':len(checks),'details':result}
    except Exception:
        traceback.print_exc()
        run_results[name]={'status':'failed','checks':len(checks),'error':traceback.format_exc()}
    print(name,run_results[name]['status'],flush=True)
    write(root/'logs'/f'{name}.checks.json',checks)
paths=[p for dir_ in (Path('src/inference_sim'),Path('astra-sim-alibabacloud/astra-sim/network_frontend/flowsim'),root/'inputs',root/'scripts')
       for p in dir_.rglob('*') if p.is_file() and p.suffix in ('.h','.cc','.py','.json')]
write(root/'source_manifest.json',{str(p):sha256(p.read_bytes()).hexdigest() for p in sorted(paths)})
passed=sum(x['status']=='passed' for x in run_results.values()); failed=len(run_results)-passed
write(root/'summary.json',{'planned':4,'executed':len(run_results),'passed':passed,'failed':failed,'skipped':0,
                           'unexecuted':4-len(run_results),'checks_passed':sum(v['checks'] for v in run_results.values()),'cases':run_results})
write(root/'meta.json',{'purpose':'64 GPU Spine Leaf EP32 closed loop','started':started,
      'finished':datetime.now().astimezone().isoformat(),'head':git('rev-parse','HEAD'),
      'submodules':git('submodule','status','--recursive').splitlines(),'python':sys.executable,
      'python_version':sys.version,'timezone':'Asia/Shanghai','commands':commands,
      'build_dir':str(build_dir),'libraries':{str(p):sha256(p.read_bytes()).hexdigest() for p in build_dir.glob('simai_flowsim/*.so')},
      'exit_code':int(bool(failed))})
raise SystemExit(int(bool(failed)))
