# GoT Keyword Counting Pipeline

> Benchmark keyword (country name) frequency counting in text passages using Graph of Thoughts, comparing 7 LLM reasoning topologies from simple IO to sentence-level decomposition.

## Overview

### What is this?

This pipeline uses the [Graph of Thoughts (GoT)](https://arxiv.org/abs/2308.09687) framework to count how many times each country name appears in a text passage. Instead of asking an LLM to count keywords in one shot, the GoT approach decomposes the text into smaller parts, counts keywords in each part independently, and then hierarchically aggregates the results — with validation to catch aggregation errors.

### Why use this?

Long text passages often cause LLMs to miss or miscount keyword occurrences. A single-pass prompt frequently produces incorrect frequency dictionaries, especially when the same keyword appears many times across a long passage. By decomposing the problem into smaller sub-tasks and merging results with validation, GoT achieves higher accuracy than chain-of-thought or tree-of-thought approaches on this task.

### When to use this?

Use this pipeline when you want to:

- **Benchmark LLM reasoning approaches** on an information extraction task
- **Compare accuracy vs. cost tradeoffs** across IO, CoT, ToT, and GoT methods
- **Study how decomposition granularity** (4 paragraphs vs. 8 vs. sentence-level) affects accuracy
- **Understand the GoT framework** through a concrete, reproducible example

**Example use cases:**

- Evaluating a new LLM on structured information extraction
- Comparing GPT-3.5 vs. GPT-4 on decompose-aggregate reasoning
- Studying the effect of validation/retry loops on LLM output quality

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key with access to GPT-3.5-turbo or GPT-4

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-spcl-graph-of-thoughts-got-keyword-counting-pipeline.git
cd workflow-spcl-graph-of-thoughts-got-keyword-counting-pipeline
pip install -r requirements.txt
```

### Configuration

1. Copy the config template and add your API key:

```bash
cp config/config_template.json config/config.json
```

2. Edit `config/config.json` and set your OpenAI API key:

```json
{
    "chatgpt": {
        "model_id": "gpt-3.5-turbo",
        "api_key": "sk-your-key-here",
        ...
    }
}
```

Alternatively, set the `OPENAI_API_KEY` environment variable (takes precedence over the config file value).

### Basic Usage

```bash
# Run a quick benchmark with IO and GoT4 on 5 samples
python scripts/run_benchmark.py \
    --config config/config.json \
    --methods io got4 \
    --samples 0 1 2 3 4 \
    --budget 5

# Run the full 7-method benchmark on all 100 samples
python scripts/run_benchmark.py \
    --config config/config.json \
    --budget 30
```

---

## Project Structure

```
workflow-spcl-graph-of-thoughts-got-keyword-counting-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── config_template.json          # LM configuration template
├── data/
│   └── countries.csv                 # Benchmark dataset (100 samples)
├── scripts/
│   ├── run_benchmark.py              # Main benchmark entry point
│   └── plot_results.py               # Generate comparison plots
└── src/
    ├── graph_of_thoughts/            # Core GoT framework
    │   ├── controller/               # Execution engine (BFS over operation DAG)
    │   ├── language_models/          # OpenAI ChatGPT integration
    │   ├── operations/               # 9 operation types + Thought + GoO DAG
    │   ├── parser/                   # Abstract response parser
    │   └── prompter/                 # Abstract prompt generator
    └── keyword_counting/             # Task-specific implementation
        ├── prompter.py               # Keyword counting prompts (split, count, aggregate, improve)
        ├── parser.py                 # JSON frequency dict extraction from LLM responses
        ├── scoring.py                # Error counting + aggregation validation
        ├── graph_topologies.py       # 7 reasoning approach definitions (IO → GoTx)
        ├── plotting.py               # Result visualization
        └── utils.py                  # Data conversion helpers
```

**Why this structure?** This is an evaluation/benchmarking workflow, so the code is organized with a clear separation between the reusable GoT framework (`src/graph_of_thoughts/`) and the task-specific implementation (`src/keyword_counting/`). The `scripts/` directory provides CLI entry points, while `config/` and `data/` keep configuration and datasets separate from code.

---

## Configuration

### Language Model Config

The config JSON file defines model parameters. Each key is a model name you can reference with `--model`:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model_id` | OpenAI model identifier | `gpt-3.5-turbo` |
| `prompt_token_cost` | Cost per 1000 prompt tokens ($) | `0.0015` |
| `response_token_cost` | Cost per 1000 response tokens ($) | `0.002` |
| `temperature` | Sampling temperature | `1.0` |
| `max_tokens` | Maximum tokens per response | `1536` |
| `api_key` | OpenAI API key (or use `OPENAI_API_KEY` env var) | `""` |

### Benchmark Parameters

| Flag | Description | Default |
|------|-------------|---------|
| `--methods` | Reasoning methods to benchmark | All 7 |
| `--samples` | Sample indices from the dataset | All 100 |
| `--budget` | Maximum API spend in dollars | `30` |
| `--model` | Model name key from the config file | `chatgpt` |

---

## Detailed Usage

### The 7 Reasoning Methods

| Method | Description | Topology |
|--------|-------------|----------|
| **IO** | Single-pass: ask LLM to count all keywords at once | Linear |
| **CoT** | Chain-of-thought: prompt includes paragraph decomposition strategy | Linear |
| **ToT** | Tree of Thoughts: generate 20 candidates, keep best, iterate 4 times | Wide tree |
| **ToT2** | Tree of Thoughts variant: 10 candidates, 6 iterations | Narrow tree |
| **GoT4** | Graph of Thoughts: split into 4 paragraphs, count each, aggregate | DAG |
| **GoT8** | Graph of Thoughts: split into 8 paragraphs, count each, aggregate | DAG |
| **GoTx** | Graph of Thoughts: split into sentences, count each, aggregate | DAG |

### GoT Execution Flow

1. **Split**: The LLM splits the passage into N sub-passages (paragraphs or sentences)
2. **Count**: For each sub-passage, generate 10 frequency dict candidates, score against local ground truth, keep the best
3. **Aggregate**: Pairwise merge frequency dicts in a binary tree pattern
4. **Validate**: After each merge, check that the merged dict sums correctly
5. **Improve**: If validation fails, ask the LLM to fix the merge (up to 3 retries)
6. **Score**: Compare the final result against ground truth

### Generating Plots

After running a benchmark:

```bash
python scripts/plot_results.py \
    --results-dir results/chatgpt_io-cot-tot-tot2-got4-got8-gotx_2024-01-01_12-00-00/ \
    --model "GPT-3.5" \
    --output keyword_counting_comparison.pdf
```

This produces a boxplot showing error counts (lower is better) and total API cost for each method.

### Running a Subset

```bash
# Only GoT methods, first 10 samples, $5 budget
python scripts/run_benchmark.py \
    --config config/config.json \
    --methods got4 got8 gotx \
    --samples 0 1 2 3 4 5 6 7 8 9 \
    --budget 5

# Compare IO vs GoT4 on GPT-4
python scripts/run_benchmark.py \
    --config config/config.json \
    --methods io got4 \
    --model chatgpt4 \
    --budget 10
```

---

## Development

### Running Syntax Checks

```bash
python -m py_compile scripts/run_benchmark.py
python -m py_compile scripts/plot_results.py
```

### Dataset

The included `data/countries.csv` contains 100 text passages with known country name frequencies, generated by prompting GPT-4 with specific constraints (16 sentences, no adjective forms of country names, consecutive mentions). Each row contains:

- `ID`: Sample index
- `Text`: The passage
- `Countries`: Ground truth list of country occurrences (in order)
- `Sentences`: Number of sentences
- `Characters`: Character count

---

## References

- [Graph of Thoughts: Solving Elaborate Problems with Large Language Models](https://arxiv.org/abs/2308.09687) — Besta et al., 2023
- [Original GoT Repository (SPCL, ETH Zurich)](https://github.com/spcl/graph-of-thoughts)

---

## License

This project is based on the [Graph of Thoughts](https://github.com/spcl/graph-of-thoughts) framework by ETH Zurich, licensed under a BSD-style license.
