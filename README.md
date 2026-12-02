# Agentic Dataset Search

A research harness for studying LLM coding agents (Claude Code, Codex) as
dataset search systems, and for testing whether dataset search benchmarks can
evaluate them fairly. On two benchmarks, ACORDAR 2.0 and Pneuma, it:

- **Compares** an agent, which searches a corpus over many steps with shell and
  search tools, against each benchmark's published baselines.
- **Audits** the benchmarks' relevance labels with two LLM judges of opposing
  stances, validated by human assessors.
- **Ablates** the agent's tools and the preprocessing one at a time, to trace
  where its lead comes from.

The pipeline has six steps, each run by its own command:

```mermaid
flowchart LR
  download --> preprocessing --> runs --> judges --> assessment --> analysis
```

| Step | What it produces |
| --- | --- |
| download | the two benchmarks, one directory per candidate |
| preprocessing | LLM summaries and other additions for each candidate |
| runs | a ranked list per query, for each configuration |
| judges | LLM verdicts that audit the benchmarks' relevance labels |
| assessment | human grades on a sample of the judges' verdicts |
| analysis | the paper's tables and figures |

## What is compared

The two benchmarks build their labels in opposite ways. ACORDAR has people grade
a pool of retrieval results, and Pneuma labels every table with a matching rule
and LLM steps. That's what lets the audit test both kinds of label.

| Benchmark | Corpus | Queries |
| --- | --- | --- |
| [Pneuma](https://github.com/TheDataStation/pneuma) | tables from five collections | content and context questions |
| [ACORDAR 2.0](https://github.com/nju-websoft/ACORDAR-2) | 31,589 RDF datasets | keywords and questions |

Four arms build up from a system with no agent, adding one capability at a
time, so each gain can be traced to its source. All four share the same corpus,
index, and preprocessing.

| Arm | Agent | Search tool | Filesystem |
| --- | --- | --- | --- |
| `hybrid_rerank` | no | the index alone | |
| `search` | yes | yes | no |
| `filesystem` | yes | no | yes |
| `search_filesystem` (headline) | yes | yes | yes |

Each arm runs with preprocessing on and off. The agent is Claude Code, and Codex
repeats the headline arm as a cross-vendor check.

## What is released

Every run, transcript, and model answer is committed, along with the human
grades, so any number in the paper can be checked or rebuilt without calling a
model.

| Released | Where | What it lets you do |
| --- | --- | --- |
| every run's rankings, cost and time | `results/runs/<id>/query_results.json` | rescore any system without rerunning it |
| every agent transcript, with corpus content redacted | `results/runs/<id>/transcripts/` | analyze the agent's behavior on each query |
| the preprocessing outputs | `results/model_outputs/preprocessing/` | rebuild the corpus additions without calling a model |
| the judges' verdicts, with quotes redacted | `results/model_outputs/judges/` | rebuild the adjudicated labels without calling a model |
| the assessment sample and the human grades | `results/assessments/` | recheck the judges against the assessors |
| the baselines' checks against their papers | `results/reproduction/` | see how closely each baseline matches its paper |

## Reproducing the paper

The [reproduction guide](REPRODUCTION.md) shows how to regenerate every table
and figure from the committed results, and how to rerun the experiments.

To judge a system we did not run:

1. Store its rankings as a run, like the baselines in
   `reproduction/acordar/baseline_runs.py`.
2. Rerun the judges (step 6). They judge only the pairs it adds.
3. Score it against any other run with `scores.per_query`, on the same
   adjudicated labels.
4. The human assessment covers only the systems we ran. To check that the
   judges do not favor the new system, grade a sample of the pairs it adds.

## Layout

The code has one package per concern, and each package imports only from those
above it in this list.

```text
agentic_dataset_search/   the code, in the order the pipeline uses it
  shared/                   model clients and stored model answers
  benchmarks/               download, queries, labels, candidate readers
  preprocessing/            per-candidate LLM preprocessors
  indexing/                 BM25, dense and reranked indexes
  agents/                   the Claude Code and Codex harnesses, sandbox
  runs/                     runs an experiment and stores its results
  judges/                   the LLM judges that audit the labels
  scoring/                  metrics and statistics
  assessment/               the assessment sample and the grading app
  analysis/                 one module per table or figure
configs/                  Hydra configs: arms, agents, benchmarks, experiments
reproduction/             the published baselines, run from their authors' code
data/                     the downloaded benchmarks (not committed)
results/                  everything the project produces
  runs/                     one directory per run
  model_outputs/            stored preprocessing answers and judge verdicts
  assessments/              the assessment sample and answer sheets
  reproduction/             the baselines' checks against their papers
  tables/, figures/         the paper's tables and figures
```

## Development

The code follows the
[Google Python Style Guide](https://google.github.io/styleguide/pyguide.html).
Before committing, run the checks below. `ruff` formats and lints the code,
`ty` checks its types, and `lint-imports` enforces the import order in Layout.

```bash
uv run ruff format .    # format
uv run ruff check .     # lint
uv run ty check         # type check
uv run lint-imports     # a package imports only from those above it in Layout
```

## License

This code is under the [BSD 3-Clause license](LICENSE).
[ACORDAR 2.0](https://github.com/nju-websoft/ACORDAR-2) is Apache-2.0 and
[Pneuma](https://github.com/TheDataStation/pneuma) is MIT. Their data and
baseline code are fetched from their authors and are not redistributed here. The
committed transcripts and model outputs hold the benchmarks' queries and may
quote short excerpts of the corpora, which stay under those licenses.

## Citation

```bibtex
TODO: add once the paper is public
```
