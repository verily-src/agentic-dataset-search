**Adding the agent lifts the score in every scope but Pneuma FeTaQA context, and a second tool helps only on ACORDAR keyword. First configuration's score minus the second's, on the adjudicated primary metric (95\% CI, permutation $p$). Capability steps and the agent's lead have preprocessing on. $p$ is Holm-adjusted over the 4 capability steps in a scope and unadjusted for the rest.**

| Scope                             | Kind            | Contrast                                                  | Difference   | 95% CI           | $p$   |
|:----------------------------------|:----------------|:----------------------------------------------------------|:-------------|:-----------------|:------|
| ACORDAR keyword, nDCG@10          | capability step | add reasoning: search vs hybrid_rerank                    | +0.034       | [0.006, 0.066]   | .054  |
|                                   | capability step | add reasoning with the shell: filesystem vs hybrid_rerank | +0.064       | [0.033, 0.097]   | <.001 |
|                                   | capability step | add scanning: search_filesystem vs search                 | +0.042       | [0.018, 0.070]   | .005  |
|                                   | capability step | add retrieval: search_filesystem vs filesystem            | +0.012       | [-0.007, 0.030]  | .224  |
|                                   | preprocessing   | preprocessing on vs off, hybrid_rerank                    | +0.002       | [-0.006, 0.012]  | .596  |
|                                   | preprocessing   | preprocessing on vs off, search                           | -0.016       | [-0.033, -0.002] | .044  |
|                                   | preprocessing   | preprocessing on vs off, filesystem                       | -0.002       | [-0.017, 0.013]  | .808  |
|                                   | preprocessing   | preprocessing on vs off, search_filesystem                | +0.004       | [-0.015, 0.023]  | .695  |
|                                   | two steps       | the agent's lead: search_filesystem vs hybrid_rerank      | +0.076       | [0.043, 0.109]   | <.001 |
| ACORDAR question, nDCG@10         | capability step | add reasoning: search vs hybrid_rerank                    | +0.072       | [0.039, 0.108]   | <.001 |
|                                   | capability step | add reasoning with the shell: filesystem vs hybrid_rerank | +0.059       | [0.020, 0.097]   | .008  |
|                                   | capability step | add scanning: search_filesystem vs search                 | +0.003       | [-0.023, 0.033]  | .847  |
|                                   | capability step | add retrieval: search_filesystem vs filesystem            | +0.016       | [-0.012, 0.047]  | .579  |
|                                   | preprocessing   | preprocessing on vs off, hybrid_rerank                    | +0.007       | [-0.010, 0.034]  | .514  |
|                                   | preprocessing   | preprocessing on vs off, search                           | -0.003       | [-0.025, 0.018]  | .829  |
|                                   | preprocessing   | preprocessing on vs off, filesystem                       | +0.008       | [-0.016, 0.037]  | .538  |
|                                   | preprocessing   | preprocessing on vs off, search_filesystem                | -0.011       | [-0.032, 0.009]  | .282  |
|                                   | two steps       | the agent's lead: search_filesystem vs hybrid_rerank      | +0.075       | [0.039, 0.116]   | <.001 |
| Pneuma FeTaQA content, hit rate@1 | capability step | add reasoning: search vs hybrid_rerank                    | +0.153       | [0.092, 0.221]   | <.001 |
|                                   | capability step | add reasoning with the shell: filesystem vs hybrid_rerank | +0.160       | [0.099, 0.237]   | <.001 |
|                                   | capability step | add scanning: search_filesystem vs search                 | +0.008       | [0.000, 0.038]   | 1.000 |
|                                   | capability step | add retrieval: search_filesystem vs filesystem            | +0.000       | [-0.023, 0.023]  | 1.000 |
|                                   | preprocessing   | preprocessing on vs off, hybrid_rerank                    | -0.008       | [-0.038, 0.015]  | .999  |
|                                   | preprocessing   | preprocessing on vs off, search                           | -0.008       | [-0.038, 0.000]  | .994  |
|                                   | preprocessing   | preprocessing on vs off, filesystem                       | +0.008       | [-0.015, 0.038]  | 1.000 |
|                                   | preprocessing   | preprocessing on vs off, search_filesystem                | +0.000       | [-0.023, 0.023]  | 1.000 |
|                                   | two steps       | the agent's lead: search_filesystem vs hybrid_rerank      | +0.160       | [0.099, 0.237]   | <.001 |
| Pneuma FeTaQA context, hit rate@1 | capability step | add reasoning: search vs hybrid_rerank                    | +0.076       | [0.000, 0.165]   | .432  |
|                                   | capability step | add reasoning with the shell: filesystem vs hybrid_rerank | +0.076       | [0.013, 0.165]   | .432  |
|                                   | capability step | add scanning: search_filesystem vs search                 | -0.013       | [-0.101, 0.063]  | 1.000 |
|                                   | capability step | add retrieval: search_filesystem vs filesystem            | -0.013       | [-0.076, 0.051]  | 1.000 |
|                                   | preprocessing   | preprocessing on vs off, hybrid_rerank                    | +0.013       | [-0.025, 0.063]  | .997  |
|                                   | preprocessing   | preprocessing on vs off, search                           | -0.013       | [-0.101, 0.063]  | 1.000 |
|                                   | preprocessing   | preprocessing on vs off, filesystem                       | -0.038       | [-0.114, 0.025]  | .452  |
|                                   | preprocessing   | preprocessing on vs off, search_filesystem                | +0.013       | [-0.063, 0.101]  | .995  |
|                                   | two steps       | the agent's lead: search_filesystem vs hybrid_rerank      | +0.063       | [0.013, 0.139]   | .124  |
