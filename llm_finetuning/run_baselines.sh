#!/bin/sh
# Pull the two baselines into the native Ollama, then evaluate each on the same validation set.
cd "$(dirname "$0")"
for m in qwen2.5:7b qwen2.5:3b; do
  ollama pull "$m"
  f=$(echo "$m" | tr ':' '-')
  python -X utf8 evaluate_model.py --model "$m" --url http://localhost:11434 --out "results/$f.json" > "results/$f.txt" 2>&1
done
echo ALL_DONE > results/baselines.done
