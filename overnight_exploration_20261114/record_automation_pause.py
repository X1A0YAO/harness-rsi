"""Read-only automation verification; record receipt in project ledger."""
import hashlib,tomllib
from pathlib import Path
import night_ledger as ledger
N=Path(__file__).resolve().parent
def main():
    a=tomllib.loads(Path('/mnt/c/Users/64313/.codex/automations/harness-rsi/automation.toml').read_text())
    if a['status']!='PAUSED' or a['id']!='harness-rsi' or a['target_thread_id']!='01a1cfe8-866b-7773-b814-d9c41844aa1e':raise RuntimeError('Pause not verified')
    if not ledger.checked_state()['morning_report_complete']:raise RuntimeError('Report must precede pause')
    receipt={'automation_id':a['id'],'status':a['status'],'kind':a['kind'],'name':a['name'],
      'target_thread_id':a['target_thread_id'],'rrule':a['rrule'],'prompt_sha256':hashlib.sha256(a['prompt'].encode()).hexdigest(),
      'updated_via':'mcp__codex_app__automation_update','report_existed_before_pause':True,'no_raw_configuration_mutation':True}
    ledger.save_new(N/'AUTOMATION_PAUSED.json',receipt)
    with ledger.lock():
        state=ledger.checked_state();state['automation_paused_after_report']=True;state['status']='WAITING_USER_REVIEW_MODEL_WORK_STOPPED'
        ledger.mutate(state,{'event':'EXISTING_AUTOMATION_PAUSED_AFTER_REPORT','automation_id':'harness-rsi','new_status':'PAUSED'})
    with (N/'WORK_LOG.md').open('a',encoding='utf-8') as f:f.write('\n## 自动化暂停\n\n晨报完成后通过桌面automation_update将harness-rsi设为PAUSED，读回配置确认；未新建定时任务，未改其提示/周期/目标聊天。等待审核，不再启动模型。\n')
    print(receipt,flush=True)
if __name__=='__main__':main()
