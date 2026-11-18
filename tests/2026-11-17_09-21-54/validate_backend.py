from pathlib import Path
import subprocess,json,csv,time,traceback,os
RUN=Path(__file__).resolve().parent
ROOT=RUN.parent.parent
BINARY=RUN/'build/flowsim/simai_flowsim/SimAI_flowsim'
records=[]
def topology(nodes,gpus_per_server,nvs,switches,links):
    ids=' '.join(map(str,range(nodes-nvs-switches,nodes)))
    return f'{nodes} {gpus_per_server} {nvs} {switches} {len(links)} A100\n'+(ids+'\n' if nvs+switches else '')+'\n'.join(f'{a} {b} {bw} {lat} 0' for a,b,bw,lat in links)+'\n'
SIMPLE=topology(3,1,0,1,[(0,2,'8Gbps','0ns'),(1,2,'8Gbps','0ns')])
LATENCY=SIMPLE.replace('0ns','100ns')
INDEPENDENT=topology(6,1,0,2,[(0,4,'8Gbps','0ns'),(1,4,'8Gbps','0ns'),(2,5,'8Gbps','0ns'),(3,5,'8Gbps','0ns')])
MULTI=topology(6,1,0,2,[(0,4,'16Gbps','0ns'),(1,4,'100Gbps','0ns'),(4,5,'8Gbps','0ns'),(5,3,'100Gbps','0ns'),(4,2,'100Gbps','0ns')])
COLLECTIVE=topology(11,4,2,1,[(i,8 if i<4 else 9,'600Gbps','20ns') for i in range(8)]+[(i,10,'100Gbps','100ns') for i in range(8)])
WORKLOAD='HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: 8 ep: 1 pp: 1 vpp: 1 ga: 1 all_gpus: 8 checkpoints: 0 checkpoint_initiates: 0\n2\nlayer0 -1 1000 ALLREDUCE 1048576 1 NONE 0 1 NONE 0 1\nlayer1 -1 1000 ALLREDUCE 1048576 1 NONE 0 1 NONE 0 1\n'
def case(name,topo,flows,expected=None,negative=False,workload=None):
    folder=RUN/'validation-acceptance'/name;folder.mkdir(parents=True,exist_ok=True)
    config=folder/'topology.txt';config.write_text(topo)
    trace=folder/'flows.csv'
    trace.write_text('id,start_ns,src,dst,bytes,class\n'+''.join(','.join(map(str,f))+'\n' for f in flows))
    output=folder/'results'
    cmd=[str(BINARY),'-n',str(config),'-o',str(output),'--flows',str(trace)]
    if workload is not None:
        path=folder/'workload.txt';path.write_text(workload);cmd+=['-w',str(path)]
    record={'name':name,'command':cmd,'expected_injected_flows':len(flows),'negative_case':negative,'status':'failed','started_wall':time.time()}
    try:
        env=dict(os.environ,AS_SEND_LAT='0',AS_NVLS_ENABLE='0')
        p=subprocess.run(cmd,cwd=folder,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60,env=env)
        (folder/'run.log').write_text(p.stdout);record['exit_code']=p.returncode
        if negative:
            assert p.returncode!=0,'invalid input unexpectedly succeeded'
            assert 'flowSim error:' in p.stdout,'failure must be explicit and diagnosed'
        else:
            assert p.returncode==0,f'backend exit {p.returncode}: '+p.stdout[-1000:]
            summary=json.loads((output/'backend_summary.json').read_text());record['backend']=summary
            assert summary['complete'] is True
            assert summary['submitted_flows']==summary['completed_flows']
            assert summary['injected_expected']==len(flows)==summary['injected_started']==summary['injected_completed']
            assert summary['max_link_capacity_excess_bytes_per_ns']<=1e-8
            data=list(csv.DictReader((output/'injected_flows.csv').open()))
            assert len(data)==len(flows)
            assert len({f['id'] for f in data})==len(flows)
            if expected is not None:
                observed={f['id']:int(f['finish_ns']) for f in data};record['expected_finish_ns']=expected;record['observed_finish_ns']=observed
                assert observed==expected,(observed,expected)
            if workload is not None:
                assert summary['collective_submitted']>0,'no actual SimCCL flows executed'
                assert summary['collective_submitted']==summary['collective_completed']==summary['send_callbacks']==summary['receive_callbacks']
                assert summary['sent_bytes']==summary['received_bytes']>0
        record['status']='passed'
    except Exception as exc:
        record['error']=str(exc);(folder/'failure.txt').write_text(traceback.format_exc())
    record['wall_seconds']=time.time()-record['started_wall'];records.append(record)
    print(name,record['status'],record.get('error',''),flush=True)
    (RUN/'validation-results-acceptance.json').write_text(json.dumps({'executed':len(records),'passed':sum(x['status']=='passed' for x in records),'failed':sum(x['status']=='failed' for x in records),'skipped':0,'cases':records},indent=2)+'\n')
    return record
case('single-flow',LATENCY,[('a',0,0,1,1000,'kv')],{'a':1200})
case('shared-bottleneck',LATENCY,[('a',0,0,1,1000,'kv'),('b',0,0,1,1000,'ep')],{'a':2200,'b':2200})
case('dynamic-arrival',SIMPLE,[('a',0,0,1,1000,'kv'),('b',500,0,1,1000,'ep')],{'a':1500,'b':2000})
case('independent-paths',INDEPENDENT,[('a',0,0,1,1000,'kv'),('b',0,2,3,1000,'ep')],{'a':1000,'b':1000})
case('full-duplex',SIMPLE,[('a',0,0,1,1000,'kv'),('b',0,1,0,1000,'ep')],{'a':1000,'b':1000})
case('progressive-filling',MULTI,[('a',0,0,3,1000,'kv'),('b',0,0,2,1000,'kv'),('c',0,1,3,1000,'ep')],{'a':2000,'b':667,'c':2000})
case('arrival-at-completion',SIMPLE,[('a',0,0,1,1000,'kv'),('b',1000,0,1,1000,'ep')],{'a':1000,'b':2000})
case('latency-once',LATENCY,[('a',0,0,1,1000,'kv'),('b',500,0,1,1000,'ep')],{'a':1700,'b':2200})
case('zero-and-local',LATENCY,[('zero',0,0,1,0,'kv'),('local',200,0,0,100,'kv')],{'zero':200,'local':200})
case('64bit-payload',SIMPLE,[('large',0,0,1,5000000000,'kv')],{'large':5000000000})
case('fractional-progress',topology(3,1,0,1,[(0,2,'1Gbps','0ns'),(1,2,'1Gbps','0ns')]),[('a',0,0,1,10,'kv'),('b',3,0,1,10,'ep')],{'a':157,'b':160})
case('units',SIMPLE.replace('8Gbps','8000Mbps').replace('0ns','0.1us'),[('a',0,0,1,1000,'kv')],{'a':1200})
case('disconnected',topology(3,1,0,1,[(0,2,'8Gbps','0ns')]),[('a',0,0,1,1000,'kv')],negative=True)
case('invalid-link-count',SIMPLE.replace('3 1 0 1 2','3 1 0 1 3'),[('a',0,0,1,1000,'kv')],negative=True)
case('unsupported-packet-loss',SIMPLE.replace('0ns 0','0ns 0.01'),[('a',0,0,1,1000,'kv')],negative=True)
case('duplicate-flow-id',SIMPLE,[('a',0,0,1,1000,'kv'),('a',1,0,1,1000,'ep')],negative=True)
case('many-simultaneous',SIMPLE,[(str(i),0,0,1,100,'kv') for i in range(100)],{str(i):10000 for i in range(100)})
case('invalid-parallelism',COLLECTIVE,[],workload=WORKLOAD.replace('ep: 1','ep: 0'),negative=True)
case('unsupported-pipeline',COLLECTIVE,[],workload=WORKLOAD.replace('pp: 1','pp: 2'),negative=True)
base=case('simccl-allreduce',COLLECTIVE,[],workload=WORKLOAD)
case('simccl-alltoall',COLLECTIVE,[],workload=WORKLOAD.replace('ALLREDUCE','ALLTOALL'))
mixed=case('simccl-with-kv',COLLECTIVE,[('background-kv',0,0,4,100000000,'kv')],workload=WORKLOAD)
if base['status']=='passed' and mixed['status']=='passed':
    base_time=max(int(row['finish_ns']) for row in csv.DictReader((RUN/'validation-acceptance/simccl-allreduce/results/collective_flows.csv').open()))
    mixed_time=max(int(row['finish_ns']) for row in csv.DictReader((RUN/'validation-acceptance/simccl-with-kv/results/collective_flows.csv').open()))
    comparison={'name':'mixed-traffic-slowdown','status':'passed' if mixed_time>base_time else 'failed','baseline_collective_finish_ns':base_time,'mixed_collective_finish_ns':mixed_time}
    records.append(comparison);print(comparison,flush=True)
(RUN/'validation-results-acceptance.json').write_text(json.dumps({'executed':len(records),'passed':sum(x['status']=='passed' for x in records),'failed':sum(x['status']=='failed' for x in records),'skipped':0,'cases':records},indent=2)+'\n')
raise SystemExit(any(x['status']=='failed' for x in records))
