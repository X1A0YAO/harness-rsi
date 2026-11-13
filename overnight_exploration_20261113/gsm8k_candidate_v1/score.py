"""Explicit numeric final-answer contract, not an official GSM8K metric replacement."""
from fractions import Fraction
import re

VERSION='unique-final-hash-exact-rational-v1'
# ASCII, proper thousands grouping, optional finite decimals and rational fraction.
INTEGER=r'(?:[0-9]+|[1-9][0-9]{0,2}(?:,[0-9]{3})+)'
DECIMAL=rf'(?:{INTEGER}(?:\.[0-9]+)?|\.[0-9]+)'
NUMBER=re.compile(rf'[+-]?(?:{DECIMAL}|{INTEGER}/{INTEGER})',re.ASCII)
def parse_number(text):
    if len(text)>128 or NUMBER.fullmatch(text) is None:return None
    try:
        value=Fraction(text.replace(',',''))
    except (ValueError,ZeroDivisionError):return None
    return value
def final_answer(response):
    if not isinstance(response,str) or len(response)>100000:return None
    if response.count('####')!=1:return None
    lines=[x.strip() for x in response.splitlines() if x.strip()]
    if not lines or not lines[-1].startswith('#### '):return None
    return parse_number(lines[-1][5:].strip())
def score(response,gold_value):
    prediction=final_answer(response)
    return {'format_valid':prediction is not None,'numeric_correct':prediction is not None and prediction==gold_value,
      'prediction':None if prediction is None else str(prediction)}
