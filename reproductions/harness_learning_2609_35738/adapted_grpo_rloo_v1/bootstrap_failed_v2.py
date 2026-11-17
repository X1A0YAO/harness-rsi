"""Create an overlay environment; never install into the historical environment."""
import hashlib, json, pathlib, subprocess, sys, sysconfig, urllib.request, venv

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
    if not RG.exists():
        run(['git', 'clone', '--depth', '1', '--branch', 'v0.1.25',
             'https://github.com/open-thought/reasoning-gym', str(RG)], timeout=180)
    got = run(['git', '-C', str(RG), 'rev-parse', 'HEAD']).strip()
    if got != '21e6d2a9a581b3e11aafe711abfd37402f8482d5':
        raise RuntimeError('Reasoning Gym commit mismatch')
    patch = UP / 'third_party/reasoning_gym/grader_tree.patch'
    reverse = subprocess.run(['git', '-C', str(RG), 'apply', '--reverse', '--check', str(patch)], capture_output=True)
    if reverse.returncode:
        run(['git', '-C', str(RG), 'apply', '--check', str(patch)])
        run(['git', '-C', str(RG), 'apply', str(patch)])
    pathlib.Path(site, 'harness_learning_sources.pth').write_text(str(UP) + '\n' + str(RG) + '\n' + str(ROOT) + '\n')
    # pip sees historical packages through .pth; all new distributions go to ENV only.
    run(['uv', 'pip', 'install', '--python', str(py),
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
    packages = json.loads(run(['uv', 'pip', 'list', '--python', str(py), '--format=json']))
    (B / 'BOOTSTRAP.json').write_text(json.dumps({'environment':str(ENV), 'historical_readonly_site':str(old),
        'reasoning_gym_commit':got, 'verl_sources':files, 'packages':packages}, indent=2))
    print('Independent overlay bootstrap completed; historical environment was not installed into.')

if __name__ == '__main__':
    main()
