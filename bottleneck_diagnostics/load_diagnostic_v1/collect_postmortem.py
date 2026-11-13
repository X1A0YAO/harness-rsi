"""System-query snapshots after terminal load failure; no GPU allocation or model calls."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
OUT = BASE / 'postmortem'
OUT.mkdir(exist_ok=False)
queries = {
    'process': ['pgrep', '-af', 'run_load_probe.py'],
    'gpu': ['nvidia-smi', '--query-gpu=name,memory.total,memory.used,memory.free,driver_version', '--format=csv'],
    'memory': ['free', '-h'],
    'kernel': ['dmesg', '--ctime'],
}
records = {}
for name, command in queries.items():
    result = subprocess.run(command, capture_output=True, text=True)
    (OUT / (name + '.log')).write_text(result.stdout + result.stderr)
    records[name] = {'command': command, 'exit_code': result.returncode, 'observed_unix_time': time.time()}
assert records['process']['exit_code'] == 1
source = ROOT / '.venv-round1/lib/python3.10/site-packages/transformers/modeling_utils.py'
text = source.read_text()
start = text.index('def caching_allocator_warmup(')
end = text.index('\ndef get_disk_only_shard_files', start)
(OUT / 'local_allocator_warmup.txt').write_text(text[start:end])
records['source'] = {'relative_path': str(source.relative_to(ROOT)),
    'sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'excerpt_lines': [6025, 6105]}
records['limitation'] = 'After-failure snapshots, not peak resource measurements; local source excerpt does not identify why CUDA allocation failed.'
(OUT / 'metadata.json').write_text(json.dumps(records, indent=2))
print(json.dumps({k: v for k, v in records.items() if k != 'source'}, indent=2))
