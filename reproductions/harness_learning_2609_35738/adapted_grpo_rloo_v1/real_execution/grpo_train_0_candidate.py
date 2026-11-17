"""Zero-shot baseline harness."""

from harness_evolve.llm import llm_acall

SYSTEM_PROMPT = (
    "You are solving a reasoning puzzle. The user message contains the full task specification.\n\n"
    "Read the instructions carefully and follow them exactly. Wrap your final answer in <answer> tags: <answer>your answer here</answer>\n"
    "Output only the answer in the requested format, no extra commentary."
)


async def solve(model, question, **kwargs):
    """Single LLM call. Returns the raw response (which should contain one <answer>...</answer> tag) as the answer field."""
    content = await llm_acall(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        max_tokens=32768,
        temperature=0.7,  # Qwen3.5 nothink contract; matches strong RG seed for controlled strong-vs-weak
        thinking=kwargs.get("thinking"),
    )
    return {"answer": content, "traces": {"method": "baseline_zero_shot"}}
    """Single LLM call. Returns the raw response (which should contain one <answer>...</answer> tag) as the answer field."""
    content = await llm_acall(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        max_tokens=32768,
        temperature=0.7,  # Qwen3.5 nothink contract; matches strong RG seed for controlled strong-vs-weak
        thinking=kwargs.get("thinking"),
    )
    return {"answer": content, "traces": {"method": "baseline_zero_shot"}}
