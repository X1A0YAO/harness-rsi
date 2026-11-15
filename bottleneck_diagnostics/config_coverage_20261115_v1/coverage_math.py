"""Exact descriptive grid contrasts; no learned gradient/variance claims."""
def analyze(matrix):
    if len(matrix)!=4 or any(len(t)!=3 or any(len(row)!=3 or any(type(x) not in (int,bool) or x not in (0,1) for x in row) for row in t) for t in matrix):raise ValueError('4x3x3 binary matrix')
    counts={f'D{d}R{r}':sum(t[d][r] for t in matrix) for d in range(3) for r in range(3)}
    order=list(counts);best=min(order,key=lambda c:(-counts[c],order.index(c)));h0=counts['D0R0']/4;h2=counts['D0R1']/4;grid=counts[best]/4
    pool=max(counts['D0R0'],counts['D0R1'])/4;oracle=sum(max(x for row in t for x in row) for t in matrix)/4
    effects=[]
    for i,t in enumerate(matrix):
        effects.append({'task_index':i,'draft_conditional':[{'d':d,'r':r,'effect_vs_D0':t[d][r]-t[0][r]} for d in (1,2) for r in range(3)],
          'review_conditional':[{'d':d,'r':r,'effect_vs_R0':t[d][r]-t[d][0]} for d in range(3) for r in (1,2)],
          'interaction':[{'d':d,'r':r,'difference_in_differences':t[d][r]-t[d][0]-t[0][r]+t[0][0]} for d in (1,2) for r in (1,2)]})
    interactions={f'D{d}R{r}':sum(t[d][r]-t[d][0]-t[0][r]+t[0][0] for t in matrix)/4 for d in (1,2) for r in (1,2)}
    if not oracle>=grid>=h0 or abs((grid-pool)+(pool-h2)-(grid-h2))>1e-12:raise AssertionError('Oracle/order/gap decomposition')
    return {'correct_counts':counts,'H0_mean':h0,'H2_mean':h2,'best_fixed_configuration':best,'best_fixed_mean':grid,'per_task_oracle_mean':oracle,
      'best_fixed_gain_vs_H0':grid-h0,'oracle_gain_vs_H0':oracle-h0,'best_old_candidate_pool_mean':pool,'coverage_gap':grid-pool,
      'within_old_pool_H2_gap':pool-h2,'total_hindsight_H2_gap':grid-h2,'effects':effects,'mean_interactions':interactions,
      'count_range':max(counts.values())-min(counts.values()),'all_counts_equal':len(set(counts.values()))==1}
