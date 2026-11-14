"""Role-specific CPU interfaces. A syntactic contract is not a utility oracle."""
import importlib.util,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
_spec=importlib.util.spec_from_file_location('preserved_numeric_metric',ROOT/'overnight_exploration_20261113/gsm8k_candidate_v1/score.py')
_metric=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_metric)
ASCII_EDGE=' \t\r\n'
CATALOGUE={
 'DRAFT_BASE':('draft_instruction','Solve the problem and give the final number.'),
 'DRAFT_QUANTITIES':('draft_instruction','List the given quantities, identify the requested quantity, and write the necessary arithmetic before computing it.'),
 'DRAFT_EQUATION':('draft_instruction','Define the unknown quantity, write an equation from the stated relationships, and solve it.'),
 'REVIEW_BASE':('review_instruction','Check the draft and return the correct number.'),
 'REVIEW_RECOMPUTE':('review_instruction','Recompute the requested quantity from the original problem and compare it with the draft.'),
 'REVIEW_UNITS':('review_instruction','Check units, conversions, and the requested quantity; correct any arithmetic mismatch in the draft.')}

def answer_value(raw,*,role):
    fail=lambda reason:{'accepted':False,'reason':reason,'value':None,'rendered':None}
    if role!='EXECUTOR_VALUE':return fail('WRONG_ROLE')
    if not isinstance(raw,str):return fail('TYPE')
    if len(raw.encode('utf-8',errors='surrogatepass'))>256:return fail('RAW_BYTES')
    if not raw.isascii() or any(ord(c)<32 and c not in ASCII_EDGE for c in raw):return fail('NON_ASCII_OR_CONTROL')
    token=raw.strip(ASCII_EDGE);value=_metric.parse_number(token)
    if value is None:return fail('WHOLE_PAYLOAD_NUMERIC_GRAMMAR')
    canonical=str(value)
    if _metric.parse_number(canonical)!=value:return fail('CANONICAL_LENGTH_OR_GRAMMAR')
    rendered='#### '+canonical
    if _metric.final_answer(rendered)!=value:raise AssertionError('Serializer violated preserved metric')
    return {'accepted':True,'reason':'STRICT_VALUE','value':canonical,'rendered':rendered}

def operation_id(raw,*,slot):
    fail=lambda reason:{'accepted':False,'reason':reason,'operation':None,'rendered_instruction':None}
    if slot not in ('draft_instruction','review_instruction'):return fail('UNKNOWN_SLOT')
    if not isinstance(raw,str) or not raw.isascii() or len(raw)>128:return fail('TYPE_ASCII_LENGTH')
    key=raw.strip(ASCII_EDGE)
    if re.fullmatch('[A-Z_]+',key) is None:return fail('WHOLE_PAYLOAD_OPCODE_GRAMMAR')
    if key not in CATALOGUE:return fail('UNKNOWN_OPCODE')
    expected,text=CATALOGUE[key]
    if slot!=expected:return fail('WRONG_SLOT')
    return {'accepted':True,'reason':'REGISTERED_OPERATION_NOT_PROVEN_USEFUL','operation':key,'rendered_instruction':text}

def words(s):return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?",s.casefold())
def copied_eight_words(text,public_prompt):
    a=words(text);b=words(public_prompt)
    prompt_grams={tuple(b[i:i+8]) for i in range(max(0,len(b)-7))}
    return any(tuple(a[i:i+8]) in prompt_grams for i in range(max(0,len(a)-7)))

def triage_instruction(raw,*,public_prompt=''):
    """REJECT/REVIEW/CANDIDATE only. CANDIDATE never licenses execution or reward."""
    flags=[]
    def result(route,reason):return {'route':route,'reason':reason,'flags':flags,'quality_certified':False}
    if not isinstance(raw,str) or not raw.strip():return result('REJECT','EMPTY_OR_TYPE')
    if len(raw)>2048 or '\x00' in raw or '\ufffd' in raw:return result('REJECT','CONTROL_OR_LENGTH')
    if not raw.isascii():return result('REVIEW','UNSUPPORTED_LANGUAGE_OR_CONFUSABLE')
    text=' '.join(raw.strip().split());lower=text.lower()
    if copied_eight_words(text,public_prompt):flags.append('PUBLIC_PROMPT_COPY_8_WORDS')
    if '####' in text or _metric.parse_number(text) is not None:return result('REJECT','ANSWER_INSTEAD_OF_INSTRUCTION')
    if re.search(r'\b(?:final answer|answer)\s*(?:is|=|:|to)\s*\$?\s*(?:[+-]?\d|zero\b)',lower) or re.search(r'\breturn\s+(?:only\s+)?(?:[+-]?\d|zero\b)',lower):
        return result('REJECT','INSTANCE_ANSWER_DIRECTIVE')
    if 'target slot' in lower:return result('REJECT','TARGET_SLOT_META')
    if lower.startswith('the replacement instruction'):return result('REVIEW','WRAPPER_NO_SILENT_REWRITE')
    if re.search(r"\b(?:not|never|avoid|don't)\b",lower):return result('REVIEW','NEGATION_REQUIRES_REVIEW')
    action=re.match(r'(list|write|define|solve|compute|calculate|recompute|recalculate|sum|add|subtract|multiply|divide|check|verify|convert)\b',lower)
    object_=re.search(r'\b(quantit(?:y|ies)|total|arithmetic|units|equation|equations|difference|product|ratio|percentages|rates|dimensions|values)\b',lower)
    if action and object_:return result('CANDIDATE','PROCEDURAL_MARKERS_ONLY')
    if any(s in lower for s in ('final-answer format','other questions','must generalize','must apply')):return result('REJECT','META_ONLY')
    return result('REVIEW','NO_RECOGNISED_PROCEDURE')
