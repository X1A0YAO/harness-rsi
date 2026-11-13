"""Tokenizer adapter and explicit future output-mask identity. No models."""
import hashlib,json

class HFCodec:
    def __init__(self,tokenizer,tokenizer_config,model_config,asset_sha256):
        self.tok=tokenizer;self.eos_id=tokenizer.eos_token_id
        self.valid_ids=set(tokenizer.get_vocab().values())
        self.embedding_size=model_config['vocab_size']
        assert self.valid_ids and max(self.valid_ids)<self.embedding_size and self.eos_id in self.valid_ids
        self.padding_ids=set(range(self.embedding_size))-self.valid_ids
        self.added_ids={int(k) for k in tokenizer_config['added_tokens_decoder']}
        self.special_ids=self.added_ids|self.padding_ids|set(tokenizer.all_special_ids)
        self.special_text=tuple(v['content'] for v in tokenizer_config['added_tokens_decoder'].values())
        self.identity=hashlib.sha256(json.dumps({'version':'qwen-codec-control-padding-mask-v1',
          'assets':asset_sha256,'blocked_ids':sorted(self.special_ids-{self.eos_id})},sort_keys=True).encode()).hexdigest()
        self.last_encoded_ids=()
    def encode(self,text):
        self.last_encoded_ids=tuple(self.tok.encode(text,add_special_tokens=False))
        return self.last_encoded_ids
    def decode(self,ids):
        return self.tok.decode(list(ids),skip_special_tokens=False,clean_up_tokenization_spaces=False)
    def valid_id(self,value):return value in self.valid_ids
    def chat(self,system,body):
        return self.tok.apply_chat_template([{'role':'system','content':system},{'role':'user','content':body}],
          tokenize=False,add_generation_prompt=True,enable_thinking=False)
