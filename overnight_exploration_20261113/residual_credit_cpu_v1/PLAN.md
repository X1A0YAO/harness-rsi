# Residual-credit information/cost gate, offline finite enumeration only

Use unchanged Round3 seven cached probability tables and four states, G4. Do not
load adapters/LM/tokenizer/GPU or change reward/optimizer/training. Existing full
information is used only to enumerate every estimator outcome, not as free inputs
to a deployable predictor. No fitting/training/MC/paid API. One CPU attempt, no retry.

Frozen predictors available before independent uniform J_i:
- zero;
- factual R_i for both components;
- existing G4 Outcome-RLOO advantage for both;
- R_i minus per-component state baseline b_j(s), frozen from the INITIAL policy's
  expectation of deletion returns. Its complete table requires16unique deletion
  labels in the hypothetical black-box ledger; charge once per arm, not free.
- oracle alpha*true_delta with alpha0.5,1,1.5,-1: identity/error controls only;
  charge full12conditions/group, since every deletion is acquired. Never label
  these8-condition deployable methods or interpret error curves as learned accuracy.

For fixed predictor t_ij, estimator is
g_R=(1/G)sum_i sum_j score_ij*[t_ij+1{J_i=j}/.5*(delta_ij-t_ij)].
Keep predictions frozen before selection. Independent J_i across4bundles. Compare
13methods: O-RLOO,F,S,Outcome-factual,Outcome-state,Residual-zero, four oracle-alpha
controls,Residual-factual,Residual-RLOO,Residual-state. Cheap Outcome-state and
Outcome-factual are required controls, not omitted if residual appears favorable.

Enumerate256ordered action groups and16selection configurations per state,7policies,
4states:7168groups and114688selection configs per residual method. Float64 complete
finite sums, not exact rational arithmetic. No new seed or model inference.
Verify means equal analytic gradient within1e-12, O/F/S covariance matches archived
Round3 within1e-12; pointwise residual mean=Full, zero=Sparse, oracle1=Full. Selection
covariance decomposition must hold, alpha-oracle extra scales(1-alpha)^2 including
the negative oracle control. Check all negative variance results instead of tuning.

Apply radial clipping to the2D LOGIT estimate at prespecified c=.05,.1,1.0 and save
expected clipped vector/covariance/bias/direction/clip probability. This is NOT
actual Qwen parameter-norm clipping, AdamW or a learning experiment. Keep raw
mean/covariance results distinct; do not require clipped means to be unbiased.

Report conditional4-state mean trace and hypothetical IID-state8D trace, separate
from historical balanced changing-policy updates. Nominal costs:O/factual/state4,
F12,S and zero/factual/RLOO/state residual8; all oracle controls12. State table setup16,
amortization horizonsT=1,4,16,64,256groups. All methods receive the same accounting
conventions; actual tokens/GPU/model/predictor latency are unmeasured and excluded,
so projected variance-times-condition products are not learning-efficiency evidence.

The fixed13-method list implies4non-selection methods*7168 plus9selection methods*
114688 =1060864weighted vectors, including duplicate identity controls. This corrects
the draft's1million arithmetic before any source freeze/execution; no policy/state/
method/configuration is added. Budget:one CPU process120seconds+5cleanup, AS2GiB,
RSS<=512MiB,<=1060864weighted vectors,32MiB artifacts. Network/heavy ML/weight-file
reads denied. Numpy allowed,
versions and old sources/data pinned, original reward imported without model code
execution. Cache unique toy reward values<=32Python calls, not real evaluator calls.
Save all finite distributions in NPZ and moments in JSON. Source freeze precedes
execution. Unexpected bias/hash/resource/identity failure stops with logs, no repair/
rerun. Subsequent saved-array moment audit/archival/reporting does not rerun policies.
Old failures remain terminal; effective overnight GPU/training authority remains0.
