import hashlib, json, pathlib
B = pathlib.Path(__file__).resolve().parent
ROOT = B.parents[2]
UP = B.parent / 'upstream'
ENV = pathlib.Path('/home/lxy/harness-learning-adapted-v1-py310-uv-env')
PY = ENV / 'bin/python'
def dump(path, data):
    with pathlib.Path(path).open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
def append(path, data):
    with pathlib.Path(path).open('a', encoding='utf-8') as f:
        f.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + '\n')
def read(path): return json.loads(pathlib.Path(path).read_text())
def sha(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2), b''): h.update(b)
    return h.hexdigest()
def digest(x): return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',',':'), allow_nan=False).encode()).hexdigest()
