"""The unchanged durable Trace implementation, separated from torch imports."""
import os
from pathlib import Path
from factor_common import freeze as encode

class Trace:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.path.open('xb'):pass
    def __call__(self,value):
        with self.path.open('ab') as f:f.write(encode(value)+b'\n');f.flush();os.fsync(f.fileno())
