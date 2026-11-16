"""Syntax/dependency check for newly added, offline-only reporting tools."""
import ast
import importlib.util
from fm_common import B, save, verify

files=list(B.glob('*.py'))
for p in files: ast.parse(p.read_text(),filename=str(p))
pins=verify()
save(B/'POSTPROCESS_CPU_CHECK.json',{'python_syntax_files':len(files),
    'runtime_source_pins_unchanged':len(pins['source_sha256']),
    'matplotlib_available':importlib.util.find_spec('matplotlib') is not None,
    'prior_inline_check_shell_quoting_failure':True,
    'prior_failure_was_before_python_execution_and_unrelated_to_running_worker':True,
    'model_loads':0,'training_updates':0})
print('PASS reporting syntax and frozen runtime pins',len(files))
