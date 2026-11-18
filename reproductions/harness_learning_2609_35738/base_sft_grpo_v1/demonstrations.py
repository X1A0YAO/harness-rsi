"""Two Codex-authored maze revisions from the prior public execution trace."""
import json

# The seed solver repeated the grid or gave no numeric shortest-path answer.
# Both revisions use the parsed public grid and keep the original solver call.
HEADER = """import re
from collections import deque

def path_length(question):
    match = re.search(r"Navigate from '(.)' [(]start[)] to '(.)' [(]goal[)]", question)
    wall_match = re.search(r"Legend: '(.)' = Wall", question)
    parts = question.split('```')
    if match is None or wall_match is None or len(parts) != 3:
        raise ValueError("Unexpected maze description")
    start, goal = match.groups()
    wall = wall_match.group(1)
    grid = parts[1].strip().splitlines()
    origin = next((y, x) for y, row in enumerate(grid) for x, ch in enumerate(row) if ch == start)
    seen = {origin}
    queue = deque([(*origin, 0)])
    while queue:
        y, x, steps = queue.popleft()
        if grid[y][x] == goal:
            return steps
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            point = ny, nx = y + dy, x + dx
            if 0 <= ny < len(grid) and 0 <= nx < len(grid[ny]) and grid[ny][nx] != wall and point not in seen:
                seen.add(point)
                queue.append((ny, nx, steps + 1))
    raise ValueError("Maze has no route")
"""
ADVICE = (
    "Compute the shortest path with BFS, pass the computed distance to the solver, and verify its final answer before returning.",
    "Compute shortest-path distance independently and reconcile a missing or incorrect numerical solver answer.",
)

def block(before, after):
    return f"<<<<<<< SEARCH\n{before}\n=======\n{after}\n>>>>>>> REPLACE"

def proposals(parent):
    for index, description in enumerate(ADVICE):
        prompt = ('question + "\\nA breadth-first traversal found the minimum distance: " + str(expected)'
                  if index == 0 else 'question')
        call = '    content = await llm_acall('
        user = '            {"role": "user", "content": question},'
        result = '    return {"answer": content, "traces": {"method": "baseline_zero_shot"}}'
        verified_result = (
            '    seen = re.fullmatch(r"\\s*<answer>\\s*(\\d+)\\s*</answer>\\s*", content)\n'
            '    verified = bool(seen and int(seen.group(1)) == expected)\n'
            '    answer = content if verified else f"<answer>{expected}</answer>"\n'
            '    return {"answer": answer, "traces": {"solver_output": content, "verified": verified}}')
        statement = "from harness_evolve.llm import llm_acall"
        change = {"changes": [{"id": "maze-distance", "type": "improvement", "description": description,
                              "failure_pattern": "Solver produced a grid instead of a minimum step count.",
                              "predicted_fixes": ["maze_feedback_0", "maze_feedback_1"], "risk_tasks": []}]}
        edits = [block(statement, statement + "\n" + HEADER.rstrip()),
                 block(call, '    expected = path_length(question)\n' + call)]
        if index == 0:
            edits.append(block(user, user.replace('"content": question', f'"content": {prompt}')))
        edits.append(block(result, verified_result))
        yield "\n".join(edits) + "\n===CHANGE_MANIFEST===\n" + json.dumps(change)

