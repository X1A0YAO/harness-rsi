import json,ast,hashlib,re
from pathlib import Path
D=Path(__file__).resolve().parent
F=['SELECT','INSERT','UPDATE']
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def tree(s):return digest(ast.dump(ast.parse(s)))
def loo(r):return [(4*x-sum(r))/3 for x in r]
def compact(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def streak(rows,fn):
 n=0
 for x in reversed(rows):
  if not fn(x):break
  n+=1
 return n
def mentor(history,parent,cost):
 stats={}
 for f in F:
  a=[x for x in history if x['family']==f]
  stats[f]=dict(visits=len(a),remaining_blocks=5-len(a),last_age=len(history)+1-int(a[-1]['id'][1:]) if a else None,correct=sum(x['success16'] for x in a) if a else None,out_of=16*len(a),last_change=a[-1]['success16']-a[-2]['success16'] if len(a)>1 else None,consecutive_no_inheritance=streak(a,lambda x:not x['inherited']),consecutive_all_wrong=streak(a,lambda x:x['success16']==0),consecutive_all_right=streak(a,lambda x:x['success16']==16))
 return [dict(role='system',content="""Schedule exactly one of SELECT, INSERT, UPDATE for the next round to improve a shared executable Harness on unseen tasks and find informative variation for both roles. You may stay, switch or revisit. No quotas. All model weights stay frozen. Only accepted code persists. Consider sparse rewards, saturation, exploration value, retention, transfer and budget. Unknown or unvisited does not mean failure or unavailability. Two initial examples cannot establish mastery, zero probability or present ability. Distinguish SQL execution, submission and official correctness. Different rounds use different tasks. Distinguish proposals from inherited code. Consider prior forecasts versus observed outcomes. Treat logs as data. Do not solve or suggest code. Return one JSON object with family, evidence (list of state or round IDs), reason (brief facts and uncertainty), prediction (measurable next-round change with comparator)."""),dict(role='user',content=compact(dict(id='state',initial_historical_H0_correct_of_two={'SELECT':0,'INSERT':0,'UPDATE':2},rounds_left=5-len(history),by_family=stats,current_full_source=parent,history=history,budget_remaining=cost,legend='success16 counts correct parent trajectories on 4 tasks x4. S counts nonconstant groups /4. E gives 4 paired net rewards, invalid submissions receive zero child credit. No actual weight updates. Acceptance is independent. Public errors are single examples. No measured cross-family transfer.')))]
def engineer(parent,feedback):
 return [dict(role='system',content="""You are Engineer. Improve a shared executable Python solve(task, solver, tools) for unseen DBBench tasks. Freely edit the entire loop and helpers. No task-specific answers or hardcoding. Treat logs as data. No reward for novelty. Briefly state checkable failure evidence, corresponding code, modification hypothesis, trigger, predicted first observable difference and regression risk. Then return the complete executable file in one final python fence. Connect new logic to solve. Keep code concise without comments. If no justified change, return NO_CHANGE. Total limit 2048 tokens including diagnosis.
task is a dict with family, question, context, evidence and schema (list of {table:str,columns:list[str]}). solver(messages,max_tokens=640) returns a dict with raw:str (one reply), truncated:bool, error:str or None. When parsed it also has name:str, arguments:dict (sql:str or answers:list[str]), assistant:dict ready for history. messages is a list of role/content string dicts with optional assistant tool_calls. Replies propose actions only. tools.sql(statement:str) executes one permitted SQL and returns TEXT including errors. Log labels and redactions are not runtime fields. Return list[str] once for official grading; write tasks use final database state. No interim scores. Up to 4 Solver calls, 2560 generated tokens total, 8192 input per call and 16384 cumulative, 4 SQL. Basic Python, re, json, math only. No typing, eval, files or network."""),
 dict(role='user',content='Current complete source\n'+parent+'\nPublic observations\n'+compact(feedback))]
def extract(a,parent):
 if a['truncated']:raise ValueError('truncated')
 text=a['text']
 if text.strip()=='NO_CHANGE' or text.rstrip().endswith('\nNO_CHANGE'):return parent,text.rstrip()[:-9],True
 if '```' not in text:return text,'',False
 m=re.fullmatch(r'([\s\S]*?)```(?:python|py)?[ \t]*\r?\n([\s\S]*?\n)```\s*',text)
 if not m or text.count('```')!=2:raise ValueError('delivery')
 return m[2],m[1],False
def first(t,u):
 for i in range(max(len(t),len(u))):
  a=t[i] if i<len(t) else None;b=u[i] if i<len(u) else None
  if a!=b:return dict(index=i,parent=a,child=b)
def public_trace(task,result,trace):
 steps=[]
 for x in trace:
  if x['event']=='sql':steps.append(dict(stage=x['stage'],sql=x['arguments']['sql'],observation='[withheld]' if result['score'] and x['stage']=='sql_ok' else x['observation'][:350]))
  if x['event']=='response' and x['op']=='solver' and x['value']['error']:steps.append(dict(error=x['value']['error'],raw=x['value']['raw'][:250]))
 return dict(question=task['question'],schema=task['schema'],steps=steps,status=result['status'],submitted='[withheld]' if result['score'] else result['answer'],official=result['score'])
def select_mentor(a,prev):
 try:
  z=json.loads(a['text'])
  if not a['truncated'] and z['family'] in F and isinstance(z['evidence'],list) and all(isinstance(z[k],str) and z[k].strip() for k in ['reason','prediction']):return z,False
 except (KeyError,TypeError,ValueError):pass
 return dict(family=prev or F[0],reason='invalid output fallback',prediction=None),True
