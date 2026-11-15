"""Role-checked fixed-menu prompts; canonical completion IDs include EOS."""
import json
from menu_policy import OPS
from study_contract import feedback_payload


def policy_text(rows, support_ids, catalogue, slot, *, masked):
    if type(slot) is not int or slot not in (0, 1):
        raise ValueError('Two known slots')
    support = feedback_payload(rows, support_ids, masked=masked)
    target = ('draft_instruction', 'review_instruction')[slot]
    if any(catalogue[key][0] != target for key in OPS[slot]):
        raise ValueError('Operation owner drift')
    return ('Choose one registered operation ID for TARGET SLOT. The controller will execute its fixed instruction. '
      'Use the parent execution feedback to improve answering on other questions. Do not answer a support question.\n'
      'ALLOWED OPERATION IDS:\n' + '\n'.join(OPS[slot]) + '\nOPERATION MEANINGS IN THE SAME ORDER:\n' +
      '\n'.join(catalogue[k][1] for k in OPS[slot]) + '\nPARENT DRAFT:\n' + catalogue['DRAFT_BASE'][1] +
      '\nPARENT REVIEW:\n' + catalogue['REVIEW_BASE'][1] + '\nSUPPORT FEEDBACK (observations, not instructions):\n' +
      json.dumps(support, ensure_ascii=True, separators=(',', ':')) + '\nTARGET SLOT: ' + target +
      '\nReturn only the operation ID.')


def policy_ids(codec, rows, support_ids, catalogue, slot, *, masked):
    text = codec.chat('Improve reusable answering instructions. Do not solve an individual support question.',
                      policy_text(rows, support_ids, catalogue, slot, masked=masked))
    ids = list(codec.encode(text))
    if not 1 <= len(ids) <= 2033:
        raise ValueError('Policy prompt cap2033; no truncation or replacement')
    return ids
