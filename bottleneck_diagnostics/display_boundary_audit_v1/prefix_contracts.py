"""Offline prefix certificates only. Never truncate or accept a model output."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from bottleneck_diagnostics.output_semantics_contract_v1.contracts import CATALOGUE,ASCII_EDGE
VALUE_ALPHABET=set('0123456789+-.,/'+ASCII_EDGE)

def value_impossibility_witness(prefix):
    """Sufficient, not complete: every accepted raw value uses this alphabet."""
    if len(prefix.encode('utf-8',errors='surrogatepass'))>256:return {'reason':'MONOTONE_RAW_BYTE_LIMIT'}
    for i,c in enumerate(prefix):
        if c not in VALUE_ALPHABET:return {'reason':'FORBIDDEN_VALUE_CHARACTER','character':c,'character_index':i}
    return None  # Unknown/recoverable, NOT a declaration of validity.

def opcode_prefix_extendable(prefix,slot):
    """Exact prefix-language membership for finite IDs plus ASCII edge whitespace."""
    if not isinstance(prefix,str) or not prefix.isascii() or len(prefix)>128:return False
    payload=prefix.lstrip(ASCII_EDGE)
    for key,(owner,_) in CATALOGUE.items():
        if owner!=slot:continue
        if key.startswith(payload) and len(prefix)+len(key)-len(payload)<=128:return True
        if payload.startswith(key) and all(c in ASCII_EDGE for c in payload[len(key):]):return True
    return False
