"""Create an overlay environment; never install into the historical environment."""
import hashlib, io, json, pathlib, subprocess, sys, sysconfig, tarfile, urllib.request, venv

B = pathlib.Path(__file__).resolve().parent
ROOT = B.parents[2]
UP = B.parent / 'upstream'
ENV = pathlib.Path('/home/lxy/harness-learning-adapted-v1-py310-uv-env')
RG = B / 'vendor' / 'reasoning-gym'

def run(argv, timeout=300):
    p = subprocess.run(argv, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    with (B / 'BOOTSTRAP.log').open('a') as f:
        f.write('$ ' + ' '.join(map(str, argv)) + '\n' + p.stdout + '\n')
    if p.returncode:
        raise RuntimeError(f'bootstrap command failed ({p.returncode}); see BOOTSTRAP.log')
    return p.stdout

def main():
    B.mkdir(exist_ok=True)
    if (B / 'BOOTSTRAP.json').exists():
        raise RuntimeError('Bootstrap already completed; do not reinstall silently')
    if not ENV.exists():
        run(['uv', 'venv', '--python', sys.executable, str(ENV)])
    py = ENV / 'bin/python'
    site = json.loads(run([str(py), '-c', 'import json,sysconfig;print(json.dumps(sysconfig.get_paths()["purelib"]))']))
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError('Run bootstrap with historical Python 3.10 interpreter; ABI must match')
    old = ROOT / '.venv-round1/lib/python3.10/site-packages'
    if not old.is_dir():
        raise RuntimeError('Historical read-only dependency path changed')
    pathlib.Path(site, 'historical_readonly.pth').write_text(str(old) + '\n')
    RG.parent.mkdir(exist_ok=True)
    commit = '21e6d2a9a581b3e11aafe711abfd37402f8482d5'
    if not RG.exists():
        url = 'https://codeload.github.com/open-thought/reasoning-gym/tar.gz/' + commit
        content = urllib.request.urlopen(url, timeout=60).read(64*1024**2+1)
        if len(content)>64*1024**2: raise RuntimeError('Source archive download cap')
        (B/'vendor/RG_ARCHIVE.json').write_text(json.dumps({'url':url,'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()}))
        with tarfile.open(fileobj=io.BytesIO(content), mode='r:gz') as tf:
            if sum(m.size for m in tf.getmembers())>512*1024**2: raise RuntimeError('Source extraction cap')
            tf.extractall(RG.parent, filter='data')
        (RG.parent/('reasoning-gym-'+commit)).rename(RG)
        (RG/'.source_commit').write_text(commit)
    got = (RG/'.source_commit').read_text().strip()
    if got != '21e6d2a9a581b3e11aafe711abfd37402f8482d5':
        raise RuntimeError('Reasoning Gym commit mismatch')
    original_patch = UP / 'third_party/reasoning_gym/grader_tree.patch'
    patch = B/'vendor/grader_tree_lf.patch'
    patch.write_bytes(original_patch.read_bytes().replace(b'\r\n',b'\n'))
    reverse = subprocess.run(['git', 'apply', '--unsafe-paths', '--directory='+str(RG), '--reverse', '--check', str(patch)], capture_output=True)
    if reverse.returncode:
        run(['git', 'apply', '--unsafe-paths', '--directory='+str(RG), '--check', str(patch)])
        run(['git', 'apply', '--unsafe-paths', '--directory='+str(RG), str(patch)])
    pathlib.Path(site, 'harness_learning_sources.pth').write_text(str(UP) + '\n' + str(RG) + '\n' + str(ROOT) + '\n')
    # pip sees historical packages through .pth; all new distributions go to ENV only.
    run(['uv', '--system-certs', 'pip', 'install', '--python', str(py), '--index-url', 'https://pypi.org/simple',
         'pytest==8.3.5', 'httpx==0.28.1', 'openai==1.109.1', 'python-dotenv==1.1.1',
         'bfi==1.0.4', 'cellpylib==2.4.0', 'magiccube==0.3.0', 'pycosat==0.6.6',
         'pyfiglet==1.0.2', 'pytz==2025.2', 'tabulate==0.9.0', 'arckit==0.1.0', 'zss==1.2.0'])
    # Fetch only numerical trainer sources, not the multi-GPU runtime/dependencies.
    files = {}
    for rel in ('verl/trainer/ppo/core_algos.py', 'verl/utils/torch_functional.py', 'verl/workers/config/actor.py'):
        url = 'https://raw.githubusercontent.com/volcengine/verl/06449b8bb9f1896d58f8e3f5739a55bb72005166/' + rel
        content = urllib.request.urlopen(url, timeout=40).read()
        target = B / 'vendor' / ('verl_' + rel.replace('/', '_'))
        target.write_bytes(content)
        files[rel] = {'url': url, 'sha256': hashlib.sha256(content).hexdigest()}
    listing = run(['uv', 'pip', 'list', '--python', str(py), '--format=json'])
    packages = json.loads(listing[listing.index('['):])
    (B / 'BOOTSTRAP.json').write_text(json.dumps({'environment':str(ENV), 'historical_readonly_site':str(old),
        'reasoning_gym_commit':got, 'verl_sources':files, 'packages':packages}, indent=2))
    print('Independent overlay bootstrap completed; historical environment was not installed into.')

if __name__ == '__main__':
    main()
