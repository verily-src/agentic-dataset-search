**Under a second vendor the agent scores close to Claude Code in three scopes and lower on ACORDAR question, with more steps and higher latency. Codex with GPT-6.1 Sol runs the headline configuration on the same queries. Scores are on adjudicated labels. Gap is Codex minus Claude Code. Steps and latency are per query, Claude Code then Codex.**

| Scope                 | Metric     | Claude Code   | Codex   | Gap [95% CI]            | Steps   | Latency (s)   |
|:----------------------|:-----------|:--------------|:--------|:------------------------|:--------|:--------------|
| ACORDAR keyword       | nDCG@10    | 0.567         | 0.540   | -0.027 [-0.074, 0.027]  | 14 / 50 | 325 / 746     |
| ACORDAR question      | nDCG@10    | 0.615         | 0.541   | -0.074 [-0.181, -0.001] | 14 / 44 | 314 / 650     |
| Pneuma FeTaQA content | hit rate@1 | 0.960         | 0.960   | tie                     | 6 / 14  | 83 / 117      |
| Pneuma FeTaQA context | hit rate@1 | 0.657         | 0.686   | +0.029 [-0.114, 0.171]  | 16 / 22 | 199 / 256     |
