# Learning rates for Phase B.
# STATS LEAD: after Phase A, run `python analysis/stats.py --logs <shared>/outputs/logs`,
# put the best LR per optimizer here, commit and push. Everyone then runs `git pull` before Phase B.
CHOSEN=0          # set to 1 once the values below are the real Phase A winners
SGD_LR=0.1
ADAMW_LR=1e-3
SF_LR=2.5e-3
