# Baseline reproduction

The published ACORDAR and Pneuma baselines, run from their authors' code on
their published data. Each script clones the upstream repo into `vendor/` at a
pinned commit and writes its checks to `results/reproduction/`.

| Benchmark | Upstream | Command | Checked against |
| --- | --- | --- | --- |
| Pneuma | `TheDataStation/pneuma` @ `8fd9f68` | `PNEUMA_COLLECTION=<collection> reproduction/pneuma/run_repro.sh` | the paper's hit rates |
| ACORDAR | `nju-websoft/ACORDAR-2` @ `d8f0600` | `reproduction/acordar/run_repro.sh` | the paper's keyword and question results |

`<collection>` is `fetaqa`, `chembl`, `chicago`, `adventure` or `public`.

```mermaid
flowchart TB
  subgraph Pneuma
    direction LR
    p1[clone] --> p2[build its venv and indexes] --> p3[check against the paper]
    p3 --> p4[run it on the queries the agent answered]
  end
  subgraph ACORDAR
    direction LR
    a1[clone] --> a2[check its run files against the paper]
    a2 --> a3[keep the queries the agent answered]
  end
  Pneuma ~~~ ACORDAR
```

Both scripts need the agent's runs in `results/runs/`, since the baselines rank
the same queries.

## Known gap

Pneuma content questions reproduce the paper closely, but context questions run
a few points low. Pneuma's approximate vector index (Chroma) is deterministic on
one machine but can differ across hardware, which may account for part of the
gap. We could not explain the rest from the released data, code or models.
