"""Recount saved process/control artifacts, never spawn or query host again."""
import gzip,hashlib,io,json,tarfile
from pathlib import Path
B=Path(__file__).resolve().parent
assert not (B/'AUDIT.json').exists()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((B/'RESULTS.json').read_text());prepared=json.loads((B/'PREPARED.json').read_text())
assert (B/'exit_code').read_text().strip()=='0' and r['status']=='PASS_CPU_PIDFD_SUPERVISION_ONLY'
assert r['controls_passed']==len(set(r['controls']))==45
for x in prepared['files']:assert sha(B/x['file'])==x['sha256']==r['source_sha256'][x['file']]
root=B.parent.parent
for path,value in r['source_anchors'].items():assert sha(root/path)==value
sentinel=json.loads((B/'execution/sentinel/ownership.json').read_text());sentinel_pid=sentinel['pid']
signals=[];started=0;children=0;rows=[]
for case in r['cases']:
    out=B/'execution'/case['case'];observed=json.loads((out/'supervisor.json').read_text())
    assert observed==case['observed'] and observed['status']==case['expected']
    if observed['worker_started']:
        started+=1;owner=json.loads((out/'ownership.json').read_text())
        assert owner['pid']==owner['pgid']==owner['sid']==observed['pid'] and len(owner['nonce_sha256'])==64
        assert observed['cleanup']['confirmed_no_live_owned'] is True
        allowed={owner['pid']}
        if (out/'fixture/dummy_child.json').exists():
            child=json.loads((out/'fixture/dummy_child.json').read_text());allowed.add(child['pid']);children+=1
        path=out/'cleanup_signals.jsonl'
        actual=[json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        for signal in actual:
            assert signal['pid'] in allowed and signal['pid']!=sentinel_pid and signal['pidfd'] is True
            assert signal['start_ticks']>=owner['start_ticks'] and signal['signal'] in ('SIGTERM','SIGKILL')
        if case['case'] in ('stubborn_deadline','orphan_child'):assert any(x['signal']=='SIGKILL' for x in actual)
        signals.extend({'case':case['case'],**x} for x in actual)
    else:assert not (out/'ownership.json').exists()
    rows.append({'case':case['case'],'status':observed['status'],'worker_started':observed['worker_started'],
      'cleanup_confirmed':observed.get('cleanup',{}).get('confirmed_no_live_owned'),
      'elapsed_seconds':observed['elapsed_seconds']})
assert started==r['dummy_root_processes']==6 and children==r['dummy_grandchildren']==2
cleanup=json.loads((B/'execution/sentinel/cleanup.json').read_text());assert cleanup['confirmed_no_live_owned']
for line in (B/'execution/sentinel/cleanup_signals.jsonl').read_text().splitlines():assert json.loads(line)['pid']==sentinel_pid
latch=B/'execution/loader_latch'
assert not (latch/'denied.json').exists()
for name in ('success','failure'):
    marker=json.loads((latch/(name+'.json')).read_text())
    assert marker['attempt_consumed'] and marker['scope_sha256']==hashlib.sha256(b'CPU_FAKE_LOADER_ONLY_NOT_REAL_AUTHORIZATION').hexdigest()
assert r['fake_loader_callbacks']=={'success':1,'failure':1}
host=json.loads((B/'HOST_OBSERVATION.json').read_text())
assert host['query_attempts']==1 and host['GPU_permission'] is False and host['model_loads']==0
if 'snapshot' in host:
    snap=host['snapshot'];headroom=(snap['commit_limit_bytes']-snap['committed_bytes'])/1024**3
    assert headroom==host['headroom_gib']
    assert (headroom>=12)==(host['status']=='HEADROOM_GATE_PASS_OBSERVATION_ONLY')
else:headroom=None
files=[{'path':p.relative_to(B).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted((B/'execution').rglob('*')) if p.is_file()]
archive=B/'execution.tar.gz'
with archive.open('xb') as out,gzip.GzipFile(fileobj=out,mode='wb',filename='',mtime=0,compresslevel=9) as z:
    with tarfile.open(fileobj=z,mode='w',format=tarfile.USTAR_FORMAT) as tar:
        for x in files:
            data=(B/x['path']).read_bytes();info=tarfile.TarInfo(x['path']);info.size=len(data);info.mtime=0;info.mode=0o644
            tar.addfile(info,io.BytesIO(data))
with tarfile.open(archive,'r:gz') as tar:
    members=tar.getmembers();assert len(members)==len(files)
    for member,x in zip(members,files):assert member.name==x['path'] and hashlib.sha256(tar.extractfile(member).read()).hexdigest()==x['sha256']
manifest={'archive':archive.name,'bytes':archive.stat().st_size,'sha256':sha(archive),'all_member_hashes_match':True,'files':files}
with (B/'LOG_ARCHIVE_MANIFEST.json').open('x') as f:json.dump(manifest,f,indent=2)
audit={'status':'PASS_SAVED_PIDFD_SUPERVISION_AUDIT','cases':rows,'verified_signal_records':signals,
 'dummy_roots':6,'dummy_grandchildren':2,'owned_sentinel_cleaned':True,
 'real_host_query_repeats':0,'saved_headroom_gib':headroom,'source_sha256':sha(Path(__file__)),
 'input_sha256':{n:sha(B/n) for n in ('RESULTS.json','PREPARED.json','HOST_OBSERVATION.json','cpu.log','exit_code')},
 'archive_sha256':manifest['sha256']}
with (B/'AUDIT.json').open('x') as f:json.dump(audit,f,indent=2)
table=['| 固定CPU场景 | 结果 | 创建假worker | 已确认无活跃拥有进程 |', '| --- | --- | --- | --- |']
for x in rows:table.append(f"| {x['case']} | {x['status']} | {'是' if x['worker_started'] else '否'} | {'是' if x['cleanup_confirmed'] else '未创建'} |")
memory_line=('保存的Windows观测提交余量为 **'+f'{headroom:.2f}'+'GiB**，通过12GiB工程门槛；' if headroom is not None else 'Windows观测不可用，保存错误且不重试；')
report=f'''# 宿主准入、单次加载门闩与拥有进程监督：CPU检查

**一次检查通过45项控制，7.51秒；6个假worker、2个假子孙及1个独立哨兵均完成
清理。没有模型/tokenizer/框架导入、GPU、真实Executor或训练。**

本项补外部监督，未编写或启动真实模型worker。旧资源函数/旧失败日志未修改，
没有更改分页文件、系统设置或关闭用户应用。只有当前测试自己创建的进程被收尾。

## 实现与固定结果

监督器从准入之前启动全局monotonic计时；先检查Windows commit余量>=12GiB，
运行中<2GiB或遥测不可用则停止。snapshot函数的超时不得超过剩余时限。新worker
以独立session启动并设置直接父死亡保护；nonce与PID启动tick/PGID/SID形成拥有
记录，清理前再次核对，并通过pidfd向具体已验证PID发信号，没有killpg/pkill。

{chr(10).join(table)}

TERM-resistant根/子孙及根exit0遗留子孙的固定场景均触发SIGKILL升级，清理后没有
活跃拥有进程。独立哨兵在每项清理后poll检查存活，信号日志没有把它列为目标；
测试结束后才由创建它的测试单独清理。zombie条目单列，不当作仍在执行的worker。
没有把退出0但留有活跃子孙当成任务成功。

## 一次加载与资源观测

`load_once`在callback之前独占创建attempt marker。两项fake callback分别测试成功/
失败；两种情况后再次调用均在callback之前拒绝。未批准时不调用callback也不建
marker。**这些callback是纯Python计数/抛异常，不是模型加载**。门闩只是防重入的
工程约束，不是用户批准真实性或密码学授权；未来仍须绑定明确审批范围/源码SHA。

{memory_line}GPU_permission仍为false、model_loads0。
这是截至snapshot时间的一次只读观测，不是物理RAM可用量、模型容量证明或运行
许可，也没有为分析重查。完整字节计数与UTC时间见HOST_OBSERVATION.json。
未来模型加载前必须重新准入，不能把现在这次通过沿用到下次实际工作。

## 审计与局限

只读审计逐项核对8个保存终态、拥有身份/信号目标、fake加载marker及原始内存
字节算式。{len(files)}个执行文件无损打包，逐成员SHA通过；没有重新运行进程网格
或第二次Windows查询。信号检查只对本次有记录的进程及继承nonce的同session成员
有效，不声称主动逃逸session或任意外部子孙已覆盖。

pidfd避免针对已经复用的PID发信号；权限/身份无法确认或仍有活跃成员则报告
STOP_CLEANUP_UNCONFIRMED，不能换成全局杀进程。父死亡保护仅直接子进程自动成立，
不承诺监督器被SIGKILL后任意子孙都会自动退出。CPU夹具自行有限时，不是实际
CUDA挂死/驱动故障或不可中断D-state的验证。真实Windows interop遥测挂起路径也
尚未验证；还需要最外层owned watchdog、模型worker授权/资源/计数与结果检查。

**GO：CPU准入/监督合同。MODIFY：实际单次模型worker和最外层硬超时仍需实现/
验证。STOP：今夜模型/GPU/训练与所有旧失败恢复。**

当前只是为28episode/60生成/0更新的真实任务候选准备基础。没有GSM8K模型分数、
RL、等成本多臂比较或Proposer迁移结果；大规模试验仍需审核，ACL目标尚未完成。

[计划](PLAN.md)、[监督代码](supervision.py)、[CPU结果](RESULTS.json)、
[只读内存观测](HOST_OBSERVATION.json)、[审计](AUDIT.json)、
[完整日志](execution.tar.gz)、[成员hash](LOG_ARCHIVE_MANIFEST.json)、[原始stdout](cpu.log)。
'''
with (B/'REPORT.md').open('x') as f:f.write(report)
assert sum(p.stat().st_size for p in B.rglob('*') if p.is_file())<16*1024**2
print(json.dumps({'status':audit['status'],'saved_headroom_gib':headroom,'archived_files':len(files),'archive_bytes':manifest['bytes']}))
