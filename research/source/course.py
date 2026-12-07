from protocol import F,compact,mentor,select_mentor
import json
def schedule(hist,parent,available):
 msg=mentor(hist,parent,dict(rounds=20-len(hist),blocks_left=available))
 msg[0]['content']=msg[0]['content'].replace('All model weights stay frozen. Only accepted code persists.','Only Engineer LoRA learns via RLOO. Solver and Mentor stay frozen. Positive best legal code is inherited independently of training. Pick any family with blocks_left > 0. First five families were replayed. Consider actual Engineer updates, regressions and stalled code. Output raw JSON, no fences, prediction must be a string.')
 d=json.loads(msg[1]['content']);d['rounds_left']=20-len(hist)
 for f in F:d['by_family'][f]['remaining_blocks']=available[f]
 d['legend']='success16 is frozen Solver on four tasks x4 parent paths. S counts nonconstant groups. E lists four net rewards including zero child credit for failed delivery. updated is an actual Engineer optimizer change. Only the best legal strictly positive program persists. No independent scores are shown.'
 msg[1]['content']=compact(d)
 return msg
def resolve(a,prev,available):
 z,fb=select_mentor(a,prev);wanted=z['family'];limited=available[wanted]<=0
 actual=next(f for f in [prev]+F if available.get(f,0)>0) if limited else wanted
 return dict(**{**z,'family':actual},requested=wanted,protocol_fallback=fb,capacity_fallback=limited,available=available),fb
if __name__=='__main__':
 a=dict(text=compact(dict(family='UPDATE',reason='x',prediction='y',evidence=[])),truncated=False)
 for k in [0,1]:
  z,fb=resolve(a,'INSERT',dict(UPDATE=k,INSERT=2,SELECT=1));assert not fb and z['family']==('UPDATE' if k else 'INSERT')
 assert resolve(dict(text='',truncated=True),'UPDATE',dict(UPDATE=0,INSERT=1,SELECT=0))[0]['family']=='INSERT'
 print('PASS free choice, exhausted and parse fallback')
