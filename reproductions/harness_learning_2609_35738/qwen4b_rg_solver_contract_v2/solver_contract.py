"""Adapt local token output with the pinned upstream message/usage formatter."""
from types import SimpleNamespace

REQUEST_FIELDS = {'max_tokens', 'temperature', 'top_p', 'top_k', 'min_p', 'presence_penalty',
                  'thinking', 'return_message', 'return_reasoning', 'timeout'}


def validate_request(kwargs):
    unsupported = set(kwargs) - REQUEST_FIELDS
    if unsupported or kwargs.get('thinking') or kwargs.get('min_p', 0):
        raise ValueError(f'Unsupported local Solver request fields: {sorted(unsupported)}; '
                         'requires thinking disabled and min_p=0')


def reply(messages, kwargs, generation):
    from harness_evolve.utils.llm import _finish

    content = generation['text']
    input_size = len(generation['prompt_ids'])
    output_size = len(generation['completion_ids'])
    usage = SimpleNamespace(prompt_tokens=input_size, completion_tokens=output_size,
                            total_tokens=input_size + output_size)
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(finish_reason='length' if generation['truncated'] else 'stop')
    response = SimpleNamespace(usage=usage, choices=[choice])
    returns_message = kwargs.get('return_message', False)
    returns_reasoning = kwargs.get('return_reasoning', False)
    value = _finish('local/frozen-qwen3-4b', messages, message, content, response,
                    return_reasoning=returns_reasoning, return_message=returns_message)
    return {'shape': 'message' if returns_message else 'reasoning' if returns_reasoning else 'text',
            'value': value}
