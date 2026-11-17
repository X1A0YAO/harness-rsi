"""Predefined public-rule tools. Never inspect metadata or reference answers."""
MAZE = '''import re
from collections import deque
async def solve(model, question, **kwargs):
    start, goal = re.search(r"Navigate from '(.)' \\(start\\) to '(.)' \\(goal\\)", question).groups()
    wall = re.search(r"Legend: '(.)' = Wall", question).group(1)
    grid = question.split('```')[1].strip().splitlines()
    sr,sc=next((r,c) for r,row in enumerate(grid) for c,ch in enumerate(row) if ch==start)
    seen={(sr,sc)};queue=deque([(sr,sc,0)])
    while queue:
        r,c,d=queue.popleft()
        if grid[r][c]==goal:return {'answer':f'<answer>{d}</answer>','traces':{'tool':'fixed_bfs'}}
        for dr,dc in ((1,0),(-1,0),(0,1),(0,-1)):
            nr,nc=r+dr,c+dc
            if 0<=nr<len(grid) and 0<=nc<len(grid[nr]) and grid[nr][nc]!=wall and (nr,nc) not in seen:
                seen.add((nr,nc));queue.append((nr,nc,d+1))
    return {'answer':'<answer>-1</answer>','traces':{'tool':'fixed_bfs'}}
'''
COUNT_PRIMES = '''import re,math
async def solve(model, question, **kwargs):
    lo,hi=map(int,re.search(r'between (\\d+) and (\\d+)',question).groups())
    n=sum(v>=2 and all(v%d for d in range(2,math.isqrt(v)+1)) for v in range(lo,hi+1))
    return {'answer':f'<answer>{n}</answer>','traces':{'tool':'fixed_prime_count'}}
'''
