"""Pending 2x2 menu/footer inputs. No parser or decoder policy changes."""
import json
from pathlib import Path
from prefix_contracts import CATALOGUE
ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'bottleneck_diagnostics/output_semantics_execution_v1/real_execution'
FOOTER_OLD='Return only the replacement instruction.'
FOOTER_NEW='Return only the operation ID.'
def prepare(tok):
    encode=lambda s:tok.encode(s,add_special_tokens=False).ids
    old=json.loads((OLD/'prepared_requests.json').read_text());contracts=json.loads((OLD/'prompt_contracts.json').read_text())
    conditions=[(0,0),(1,0),(0,1),(1,1)];planned=[];proofs=[]
    for stream_i,receipt in enumerate((9,11,13,15)):
        q=old[receipt];m=q['metadata'];slot=m['slot']
        c=next(c for c in contracts if c['axis']=='B' and c['candidate']==m['candidate'] and c['slot']==slot)
        first=c['new_first_piece'];first_ids=encode(first);ids=q['input_ids']
        assert ids[:len(first_ids)]==first_ids
        items=[(k,text) for k,(owner,text) in CATALOGUE.items() if owner==slot]
        inline='ALLOWED OPERATIONS:\n'+'\n'.join(k+': '+text for k,text in items)+'\nPARENT DRAFT:\n'
        separated=('ALLOWED OPERATION IDS:\n'+'\n'.join(k for k,_ in items)+
          '\nOPERATION MEANINGS IN THE SAME ORDER:\n'+'\n'.join(text for _,text in items)+'\nPARENT DRAFT:\n')
        assert first.count(inline)==1
        first_new=first.replace(inline,separated,1)
        # Pick a token-aligned, reversible suffix containing the complete old footer.
        for n in range(1,len(ids)+1):
            suffix=ids[-n:];tail=tok.decode(suffix,skip_special_tokens=False)
            if tail.count(FOOTER_OLD)==1 and encode(tail)==suffix:break
        else:raise AssertionError('No reversible footer segment')
        tail_new=tail.replace(FOOTER_OLD,FOOTER_NEW,1)
        assert len(first_ids)+n<len(ids)
        middle=ids[len(first_ids):-n]
        # A cyclic order balances each cell across four positions/streams.
        order=conditions[stream_i:]+conditions[:stream_i]
        for d,f in order:
            variant=(encode(first_new) if d else first_ids)+middle+(encode(tail_new) if f else suffix)
            if (d,f)==(0,0):assert variant==ids
            out=json.loads(json.dumps(q));out['receipt']=len(planned);out['input_ids']=variant
            out['metadata']={**m,'arm':'OP_ID','display_factor':d,'footer_factor':f,'condition':f'D{d}F{f}',
              'historical_receipt':receipt,'stream_block':stream_i}
            assert out['max_new_tokens']==64 and 1<=len(variant)<=2048
            planned.append(out)
        proofs.append({'historical_receipt':receipt,'candidate':m['candidate'],'slot':slot,'stream_id':q['stream_id'],
          'D0_first_piece':first,'D1_first_piece':first_new,'F0_tail':tail,'F1_tail':tail_new,
          'unchanged_middle_ids':middle,'catalogue_items_unchanged':items,'condition_order':order})
    assert len(planned)==16 and sum(q['max_new_tokens'] for q in planned)==1024
    return planned,proofs
