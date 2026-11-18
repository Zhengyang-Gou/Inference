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
def case(name,topo,flows,expected=None,negative=False,workload=None,env_overrides=None):
    folder=RUN/'collective-acceptance'/name;folder.mkdir(parents=True,exist_ok=True)
    config=folder/'topology.txt';config.write_text(topo)
    trace=folder/'flows.csv'
    trace.write_text('id,start_ns,src,dst,bytes,class\n'+''.join(','.join(map(str,f))+'\n' for f in flows))
    output=folder/'results'
    cmd=[str(BINARY),'-n',str(config),'-o',str(output),'--flows',str(trace)]
    if workload is not None:
        path=folder/'workload.txt';path.write_text(workload);cmd+=['-w',str(path)]
    record={'name':name,'command':cmd,'expected_injected_flows':len(flows),'negative_case':negative,'status':'failed','started_wall':time.time()}
    try:
        env=dict(os.environ,AS_SEND_LAT='0',AS_NVLS_ENABLE='0');env.update(env_overrides or {})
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
    for record in [pat_ag,pat_rs]:
    diagnostic=(RUN/'collective-acceptance'/record['name']/'run.log').read_text()
    if 'PAT flows lack receive/dependency metadata' not in diagnostic:
        record['status']='failed';record['error']='PAT-specific diagnostic missing'
(RUN/'collective-acceptance-results.json').write_text(json.dumps({'executed':len(records),'passed':sum(x['status']=='passed' for x in records),'failed':sum(x['status']=='failed' for x in records),'skipped':0,'cases':records},indent=2)+'\n')
    return record

ep_workload=WORKLOAD.replace('model_parallel_NPU_group: 8 ep: 1','model_parallel_NPU_group: 2 ep: 4').replace('ALLREDUCE','ALLTOALL_EP')
ep_base=case('simccl-ep-alltoall',COLLECTIVE,[],workload=ep_workload)
ep_mixed=case('simccl-ep-with-kv',COLLECTIVE,[('kv',0,0,4,100000000,'kv')],workload=ep_workload)
if ep_base['status']=='passed' and ep_mixed['status']=='passed':
    baseline=max(int(row['finish_ns']) for row in csv.DictReader((RUN/'collective-acceptance/simccl-ep-alltoall/results/collective_flows.csv').open()))
    mixed=max(int(row['finish_ns']) for row in csv.DictReader((RUN/'collective-acceptance/simccl-ep-with-kv/results/collective_flows.csv').open()))
    records.append({'name':'ep-kv-contention','status':'passed' if mixed>baseline else 'failed','baseline_collective_finish_ns':baseline,'mixed_collective_finish_ns':mixed})
single_node=topology(10,8,1,1,[(i,8,'600Gbps','20ns') for i in range(8)]+[(i,9,'100Gbps','100ns') for i in range(8)])
nvls=case('simccl-nvls',single_node.replace('A100','H100'),[],workload=WORKLOAD.replace('1048576','4194304'),env_overrides={'AS_NVLS_ENABLE':'1'})
if nvls['status']=='passed':
    algorithms={int(row['algorithm']) for row in csv.DictReader((RUN/'collective-acceptance/simccl-nvls/results/collective_flows.csv').open())}
    assert 4 in algorithms,('NVLS algorithm was not actually exercised',algorithms)
pat_topology=topology(9,1,0,1,[(i,8,'100Gbps','100ns') for i in range(8)])
case('simccl-ring-allgather',pat_topology,[],workload=WORKLOAD.replace('ALLREDUCE','ALLGATHER'),env_overrides={'SIMAI_PAT_ENABLE':'0'})
pat_ag=case('simccl-pat-allgather-rejected',pat_topology,[],workload=WORKLOAD.replace('ALLREDUCE','ALLGATHER'),negative=True)
case('simccl-ring-reducescatter',pat_topology,[],workload=WORKLOAD.replace('ALLREDUCE','REDUCESCATTER'),env_overrides={'SIMAI_PAT_ENABLE':'0'})
pat_rs=case('simccl-pat-reducescatter-rejected',pat_topology,[],workload=WORKLOAD.replace('ALLREDUCE','REDUCESCATTER'),negative=True)
for record in [pat_ag,pat_rs]:
    diagnostic=(RUN/'collective-acceptance'/record['name']/'run.log').read_text()
    if 'PAT flows lack receive/dependency metadata' not in diagnostic:
        record['status']='failed';record['error']='PAT-specific diagnostic missing'
(RUN/'collective-acceptance-results.json').write_text(json.dumps({'executed':len(records),'passed':sum(x['status']=='passed' for x in records),'failed':sum(x['status']=='failed' for x in records),'skipped':0,'cases':records},indent=2)+'\n')
raise SystemExit(any(x['status']=='failed' for x in records))
