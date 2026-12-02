**The agent's score barely moves between reruns, even where its top answer does. Three reruns of the headline agent on the same 20 queries per scope, on adjudicated labels. On Pneuma FeTaQA context the reruns rank the same table first on only 20\% of queries, yet score the same: their different top tables are equally relevant.**

| Scope                 | Metric     | Top-1 agreement   | Mean score   | SD across reruns   |
|:----------------------|:-----------|:------------------|:-------------|:-------------------|
| ACORDAR keyword       | nDCG@10    | 0.750             | 0.635        | 0.044              |
| ACORDAR question      | nDCG@10    | 0.750             | 0.654        | 0.013              |
| Pneuma FeTaQA content | hit rate@1 | 0.750             | 0.950        | 0.000              |
| Pneuma FeTaQA context | hit rate@1 | 0.200             | 0.833        | 0.000              |
