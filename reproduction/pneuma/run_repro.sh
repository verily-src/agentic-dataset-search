#!/usr/bin/env bash
# Reproduces one Pneuma collection as its experiments README does. Each step
# skips if its output exists.
#
#   build Pneuma's venv, models, indices -> check hit rates against the paper
#   -> rank the agent's queries -> log the rankings as baseline runs
#
# Usage: PNEUMA_COLLECTION=fetaqa reproduction/pneuma/run_repro.sh
#   PNEUMA_COLLECTION  Pneuma's short name for the collection (required):
#                      fetaqa, chembl, chicago, adventure, public.
#   AGENT_EXPERIMENT   The agent experiment whose queries the baseline ranks
#                      (default: pneuma for fetaqa, characteristics_pneuma
#                      otherwise, or pilot_pneuma for the pilot).
#
# The last two steps need this collection's agent runs in results/runs.
# Logging runs under the ambient python, not a Pneuma venv.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADS="$(cd "$HERE/../.." && pwd)"                     # agentic_dataset_search root
VENDOR="$ADS/reproduction/vendor"
PNEUMA="$VENDOR/pneuma"
RETRIEVER_VENV="$VENDOR/pneuma_retriever_venv"
RPY="$RETRIEVER_VENV/bin/python"
DATA="$ADS/data/pneuma/benchmarks"
RETR="$PNEUMA/experiments/pneuma_retriever"
PIN="8fd9f68a29d6e4ef8b3a5556dbbc2c2e316d2e3a"
COLLECTION="${PNEUMA_COLLECTION:?set PNEUMA_COLLECTION (fetaqa|chembl|chicago|adventure|public)}"
# Our content benchmark files use the full corpus name (e.g. chembl_10K).
CONTENT_NAME="$(PYTHONPATH="$ADS" python -c "from agentic_dataset_search.benchmarks import data_loader
print(data_loader.pneuma_collection_from_short_name('$COLLECTION'))")"


echo "=== clone pneuma @ $PIN ==="
if [ ! -d "$PNEUMA/.git" ]; then
  mkdir -p "$VENDOR"
  git clone https://github.com/TheDataStation/pneuma.git "$PNEUMA"
fi
# Downloads and indices are untracked, so --force leaves them.
git -C "$PNEUMA" checkout --quiet --force "$PIN"

# Pneuma has no lock file, so --exclude-newer resolves its unpinned
# dependencies as of 2025-02-15, when both requirements files last changed.
echo "=== retriever venv: their retriever + context requirements, as of 2025-02-16 ==="
if [ ! -f "$RETRIEVER_VENV/.complete" ]; then
  rm -rf "$RETRIEVER_VENV"
  uv venv --python 3.12.2 "$RETRIEVER_VENV"
  # flash_attn is never imported, and its build needs torch installed first.
  uv pip install --python "$RPY" --exclude-newer 2025-02-16 \
    -r <(grep -v '^flash_attn' "$RETR/requirements.txt") -r "$PNEUMA/benchmark_generator/context/requirements.txt"
  touch "$RETRIEVER_VENV/.complete"
else
  echo "retriever venv exists"
fi

# Pneuma downloads these outside its environment, so they run with uvx.
echo "=== embedding model BAAI/bge-base-en-v1.5 -> experiments/models/bge-base ==="
if [ ! -d "$PNEUMA/experiments/models/bge-base" ]; then
  uvx --from huggingface_hub hf download BAAI/bge-base-en-v1.5 --local-dir "$PNEUMA/experiments/models/bge-base"
else
  echo "model present"
fi

echo "=== LLM Judge model Qwen/Qwen2.5-7B-Instruct -> experiments/models/qwen (~15GB) ==="
if [ ! -d "$PNEUMA/experiments/models/qwen" ]; then
  uvx --from huggingface_hub hf download Qwen/Qwen2.5-7B-Instruct --local-dir "$PNEUMA/experiments/models/qwen"
else
  echo "judge present"
fi

echo "=== content summaries (Drive folder 1FfSU...) ==="
SUM="$PNEUMA/experiments/pneuma_summarizer/summaries"
if [ ! -f "$SUM/schema_narrations/${COLLECTION}_splitted.jsonl" ]; then
  mkdir -p "$SUM"
  ( cd "$SUM" && uvx gdown --folder --no-cookies --quiet \
      https://drive.google.com/drive/folders/1FfSU_8LbfyBN1QNBaufzdLGASvATV0Iz -O . )
else
  echo "summaries present"
fi

echo "=== wire our benchmark + contexts into the vendored repo's expected paths ==="
mkdir -p "$PNEUMA/data_src/benchmarks/content" "$PNEUMA/data_src/benchmarks/context/$COLLECTION"
ln -sf "$DATA/content/${CONTENT_NAME}.jsonl" "$PNEUMA/data_src/benchmarks/content/pneuma_${CONTENT_NAME}_questions_annotated.jsonl"
ln -sf "$DATA/context/$COLLECTION/contexts_${COLLECTION}_merged.jsonl" "$PNEUMA/data_src/benchmarks/context/$COLLECTION/contexts_${COLLECTION}_merged.jsonl"
ln -sf "$DATA/context/$COLLECTION/bx_${COLLECTION}.jsonl" "$PNEUMA/data_src/benchmarks/context/$COLLECTION/bx_${COLLECTION}.jsonl"

echo "=== cap the vector index add batch under Chroma's limit ==="
# This Python's SQLite caps a Chroma batch at 5461, below index_vector.py's
# 30000. Smaller batches add the same documents in the same order.
sed -i 's/len(documents), 30000)/len(documents), 5000)/; s/i + 30000/i + 5000/g' "$RETR/index_vector.py"

echo "=== build content+context indices (FTS fast; VS slow ~tens of min) ==="
if [ ! -d "$RETR/indices/fulltext-index-${COLLECTION}-schema_narrations-sample_rows-context" ]; then
  ( cd "$RETR" && "$RPY" index_full_text.py -d "$COLLECTION" -ctx True )
fi
# An interrupted build never writes the marker, so it is rebuilt.
VIDX="$RETR/indices/vector-index-${COLLECTION}-schema_narrations-sample_rows-context"
if [ ! -f "$VIDX/.complete" ]; then
  rm -rf "$VIDX"
  # Separate statements, so set -e aborts a failed build before the marker.
  ( cd "$RETR" && "$RPY" index_vector.py -d "$COLLECTION" -ctx True )
  touch "$VIDX/.complete"
fi

echo "=== question embeddings (content + context, both variants) ==="
if [ ! -f "$RETR/embeddings/embed-${COLLECTION}-questions-content-True.txt" ]; then
  ( cd "$RETR" && "$RPY" produce_question_embeddings.py -d "$COLLECTION" -q content context )
fi

# The next two steps run the LLM Judge, whose deterministic CUDA needs this.
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

echo "=== evaluate: Table 2 and the full system's hit rates for '$COLLECTION' (ours vs published) ==="
FAITHFULNESS="$(PYTHONPATH="$ADS" python -c "from agentic_dataset_search import paths
print(paths.REPRODUCTION_RESULTS_DIR / 'pneuma' / 'faithfulness' / '$COLLECTION.json')")"
if [ ! -f "$FAITHFULNESS" ]; then
  PYTHONPATH="$RETR:$PNEUMA:$ADS" PNEUMA_RETRIEVER="$RETR" PNEUMA_BENCH="$DATA" \
    PNEUMA_COLLECTION="$COLLECTION" "$RPY" "$HERE/faithfulness.py"
else
  echo "faithfulness present: $FAITHFULNESS"
fi

echo "=== pneuma_full rankings over the agent's queries (needs the agent runs) ==="
PYTHONPATH="$RETR:$PNEUMA:$ADS" PNEUMA_COLLECTION="$COLLECTION" PNEUMA_RETRIEVER="$RETR" \
  "$RPY" -m reproduction.pneuma.sampled_baseline

echo "=== log the baseline rankings as runs (agentic env, not a Pneuma venv) ==="
PYTHONPATH="$ADS" PNEUMA_COLLECTION="$COLLECTION" python -m reproduction.pneuma.log_baseline_runs
