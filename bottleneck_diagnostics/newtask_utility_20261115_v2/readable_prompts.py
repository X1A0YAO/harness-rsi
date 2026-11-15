"""Decode saved byte-vocabulary IDs for audit, without a tokenizer instance."""
import gzip,json
from utility_common import B,MODEL_SCOPE,read,sha,dump,digest
def main():
    scope=read(MODEL_SCOPE)['model'];asset=__import__('pathlib').Path(scope['native_path'])/'tokenizer.json'
    if sha(asset)!='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4':raise RuntimeError('Vocabulary SHA')
    data=read(asset)
    if data['decoder']['type']!='ByteLevel' or data['model']['type']!='BPE':raise RuntimeError('Unsupported decode type')
    reverse={v:k for k,v in data['model']['vocab'].items()};added={x['id']:x['content'] for x in data['added_tokens']}
    byte_list=list(range(33,127))+list(range(161,173))+list(range(174,256));chars=byte_list[:];n=0
    for byte in range(256):
        if byte not in byte_list:byte_list.append(byte);chars.append(256+n);n+=1
    inv={chr(c):b for b,c in zip(byte_list,chars)}
    def decode(ids):
        buf=bytearray();parts=[]
        for token in ids:
            if token in added:
                if buf:parts.append(bytes(buf).decode('utf-8'));buf.clear()
                parts.append(added[token])
            else:buf.extend(inv[c] for c in reverse[token])
        if buf:parts.append(bytes(buf).decode('utf-8'))
        return ''.join(parts)
    flow=read(B/'real_execution/flow/summary.json');all_data=read(B/'DATA.json');checks=[];out=B/'READABLE_PROMPTS.jsonl.gz'
    with out.open('xb') as f:
        with gzip.GzipFile(fileobj=f,mode='wb',mtime=0) as z:
            for q,r in zip(flow['requests'],flow['responses']):
                text=decode(q['input_ids'])
                if decode(r['result']['kept_ids'])!=r['result']['text']:raise RuntimeError('Saved output decode mismatch')
                if q['role']=='proposer':
                    clean=all(x['id'] not in text and x['question'] not in text for x in all_data['query'])
                    if not clean:raise RuntimeError('Query text/ID in Proposer prompt')
                    checks.append({'receipt':q['receipt'],'no_query_full_question_or_ID':clean,'phase':q['phase'],'support_IDs_only':q['task_ids']==[x['id'] for x in all_data['support']]})
                row={'receipt':q['receipt'],'role':q['role'],'phase':q['phase'],'metadata':q['metadata'],'input_ids_sha256':digest(q['input_ids']),'full_prompt_text':text}
                z.write(json.dumps(row,ensure_ascii=False).encode()+b'\n')
    dump(B/'READABLE_PROMPTS_AUDIT.json',{'status':'PASS_BYTE_VOCABULARY_DECODE_AUDIT','vocabulary_SHA':sha(asset),'output_sha256':sha(out),
      'prompts':len(flow['requests']),'actor_query_checks':checks,'Qwen_loads':0,'HF_Rust_tokenizer_instances':0,'model_calls':0,'new_task_scores':0,'updates':0})
    print({'status':'PASS_READABLE_PROMPTS','prompts':len(flow['requests']),'gzip_bytes':out.stat().st_size},flush=True)
if __name__=='__main__':main()
