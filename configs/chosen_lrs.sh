# Learning rates for Phase B.
# STATS LEAD: after Phase A, run `python analysis/stats.py --logs <shared>/outputs/logs`,
# put the best LR per optimizer here, commit and push. Everyone then runs `git pull` before Phase B.
CHOSEN=1          # set to 1 once the values below are the real Phase A winners
SGD_LR=0.2
ADAMW_LR=.002
SF_LR=.005
