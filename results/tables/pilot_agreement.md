**Each agent configuration scores about the same in its full run as in its pilot. The full run includes the pilot's queries, so the two runs are compared on those queries, scored on adjudicated labels. Gap is the full run minus the pilot, and ranges from $-0.03$ to $+0.09$. Query SD is how much one query's score differs between the two runs.**

| Scope                 | Arm               | Preprocessing   | Metric     | Queries   | Pilot   | Full   | Gap    | 95% CI          | Query SD   |
|:----------------------|:------------------|:----------------|:-----------|:----------|:--------|:-------|:-------|:----------------|:-----------|
| ACORDAR keyword       | filesystem        | off             | nDCG@10    | 50        | 0.559   | 0.572  | +0.013 | [-0.018, 0.044] | 0.045      |
|                       | filesystem        | on              | nDCG@10    | 50        | 0.553   | 0.560  | +0.007 | [-0.021, 0.051] | 0.046      |
|                       | search            | off             | nDCG@10    | 50        | 0.538   | 0.555  | +0.017 | [-0.003, 0.037] | 0.033      |
|                       | search            | on              | nDCG@10    | 50        | 0.538   | 0.518  | -0.020 | [-0.056, 0.006] | 0.042      |
|                       | search_filesystem | off             | nDCG@10    | 50        | 0.556   | 0.557  | +0.001 | [-0.022, 0.045] | 0.039      |
|                       | search_filesystem | on              | nDCG@10    | 50        | 0.573   | 0.567  | -0.006 | [-0.051, 0.029] | 0.048      |
| ACORDAR question      | filesystem        | off             | nDCG@10    | 39        | 0.590   | 0.582  | -0.008 | [-0.046, 0.039] | 0.051      |
|                       | filesystem        | on              | nDCG@10    | 39        | 0.611   | 0.589  | -0.022 | [-0.061, 0.037] | 0.062      |
|                       | search            | off             | nDCG@10    | 39        | 0.644   | 0.641  | -0.002 | [-0.042, 0.031] | 0.040      |
|                       | search            | on              | nDCG@10    | 39        | 0.656   | 0.630  | -0.026 | [-0.074, 0.007] | 0.047      |
|                       | search_filesystem | off             | nDCG@10    | 39        | 0.609   | 0.609  | +0.000 | [-0.038, 0.064] | 0.059      |
|                       | search_filesystem | on              | nDCG@10    | 39        | 0.627   | 0.619  | -0.008 | [-0.052, 0.019] | 0.039      |
| Pneuma FeTaQA content | filesystem        | off             | hit rate@1 | 50        | 0.960   | 0.960  | tie    |                 | 0.000      |
|                       | filesystem        | on              | hit rate@1 | 50        | 0.940   | 0.960  | +0.020 | [0.000, 0.100]  | 0.014      |
|                       | search            | off             | hit rate@1 | 50        | 0.920   | 0.960  | +0.040 | [0.000, 0.140]  | 0.028      |
|                       | search            | on              | hit rate@1 | 50        | 0.920   | 0.940  | +0.020 | [0.000, 0.100]  | 0.014      |
|                       | search_filesystem | off             | hit rate@1 | 50        | 0.960   | 0.960  | tie    |                 | 0.000      |
|                       | search_filesystem | on              | hit rate@1 | 50        | 0.960   | 0.960  | tie    |                 | 0.000      |
| Pneuma FeTaQA context | filesystem        | off             | hit rate@1 | 35        | 0.686   | 0.771  | +0.086 | [0.029, 0.229]  | 0.061      |
|                       | filesystem        | on              | hit rate@1 | 35        | 0.629   | 0.657  | +0.029 | [-0.114, 0.171] | 0.141      |
|                       | search            | off             | hit rate@1 | 35        | 0.600   | 0.629  | +0.029 | [-0.086, 0.171] | 0.101      |
|                       | search            | on              | hit rate@1 | 35        | 0.571   | 0.629  | +0.057 | [-0.029, 0.171] | 0.081      |
|                       | search_filesystem | off             | hit rate@1 | 35        | 0.571   | 0.629  | +0.057 | [-0.029, 0.171] | 0.081      |
|                       | search_filesystem | on              | hit rate@1 | 35        | 0.686   | 0.657  | -0.029 | [-0.171, 0.086] | 0.101      |
