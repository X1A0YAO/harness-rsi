"""Pure stdlib durable trace, preserving the frozen decoder's JSONL format."""
import json,os
from pathlib import Path
def encode(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
class Trace:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.path.open('xb'):pass
    def __call__(self,value):
        with self.path.open('ab') as f:f.write(encode(value)+b'\n');f.flush();os.fsync(f.fileno())
