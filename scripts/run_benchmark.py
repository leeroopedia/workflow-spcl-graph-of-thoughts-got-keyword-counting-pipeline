#!/usr/bin/env python3
"""
Run the keyword counting benchmark across multiple reasoning approaches.

Usage:
    python scripts/run_benchmark.py --config config/config_template.json
    python scripts/run_benchmark.py --config config/config_template.json --methods io cot got4
    python scripts/run_benchmark.py --config config/config_template.json --budget 10 --samples 0 1 2 3 4
    python scripts/run_benchmark.py --help
"""

import argparse
import csv
import datetime
import json
import logging
import os
import sys
from typing import Callable, List

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from graph_of_thoughts import controller, language_models, operations
from keyword_counting import (
    KeywordCountingPrompter,
    KeywordCountingParser,
    io, cot, tot, tot2, got4, got8, gotx,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

METHOD_REGISTRY = {
    "io": io,
    "cot": cot,
    "tot": tot,
    "tot2": tot2,
    "got4": got4,
    "got8": got8,
    "gotx": gotx,
}


def run(
    data_ids: List[int],
    methods: List[Callable[[], operations.GraphOfOperations]],
    budget: float,
    lm_name: str,
    config_path: str,
    data_path: str,
) -> float:
    """
    Execute each specified method for each sample while the budget is not exhausted.

    :param data_ids: Indices of the samples to run.
    :param methods: List of functions to generate Graphs of Operations.
    :param budget: Language model budget in dollars.
    :param lm_name: Name of the language model configuration.
    :param config_path: Path to the LM config JSON file.
    :param data_path: Path to the countries CSV dataset.
    :return: Spent budget in dollars.
    """
    orig_budget = budget
    data = []
    with open(data_path, "r") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            data.append([int(row[0]), row[1], row[2]])

    all_potential_countries = list(
        set([country for row in data for country in row[2][1:-1].split(", ")])
    )

    if data_ids is None or len(data_ids) == 0:
        data_ids = list(range(len(data)))
    selected_data = [data[i] for i in data_ids]

    results_dir = os.path.join(os.path.dirname(data_path), "..", "results")
    os.makedirs(results_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    extra_info = f"{lm_name}_{'-'.join([method.__name__ for method in methods])}"
    folder_name = f"{extra_info}_{timestamp}"
    results_folder = os.path.join(results_dir, folder_name)
    os.makedirs(results_folder)

    config = {
        "data": selected_data,
        "methods": [method.__name__ for method in methods],
        "lm": lm_name,
        "budget": budget,
    }
    with open(os.path.join(results_folder, "config.json"), "w") as f:
        json.dump(config, f)

    logging.basicConfig(
        filename=os.path.join(results_folder, "log.log"),
        filemode="w",
        format="%(name)s - %(levelname)s - %(message)s",
        level=logging.DEBUG,
    )

    for method in methods:
        os.makedirs(os.path.join(results_folder, method.__name__))

    for sample in selected_data:
        logger.info(f"Running data {sample[0]}: {sample[1][:80]}...")
        if budget <= 0.0:
            logger.error(f"Budget depleted. Data {sample[0]} not run.")
            break
        for method in methods:
            logger.info(f"Running method {method.__name__} (budget left: ${budget:.4f})")
            if budget <= 0.0:
                logger.error(f"Budget depleted. Method {method.__name__} not run.")
                break
            lm = language_models.ChatGPT(
                config_path,
                model_name=lm_name,
                cache=True,
            )
            operations_graph = method(all_potential_countries)
            executor = controller.Controller(
                lm,
                operations_graph,
                KeywordCountingPrompter(),
                KeywordCountingParser(),
                {
                    "original": sample[1],
                    "ground_truth": sample[2],
                    "current": "",
                    "phase": 0,
                    "method": method.__name__,
                },
            )
            try:
                executor.run()
            except Exception as e:
                logger.error(f"Exception: {e}")
            path = os.path.join(
                results_folder,
                method.__name__,
                f"{sample[0]}.json",
            )
            executor.output_graph(path)
            budget -= lm.cost

    logger.info(f"Benchmark complete. Total spent: ${orig_budget - budget:.4f}")
    logger.info(f"Results saved to: {results_folder}")
    return orig_budget - budget


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the language model configuration JSON file.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "..", "data", "countries.csv"),
        help="Path to the countries CSV dataset.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["io", "cot", "tot", "tot2", "got4", "got8", "gotx"],
        choices=list(METHOD_REGISTRY.keys()),
        help="Reasoning methods to benchmark.",
    )
    parser.add_argument(
        "--samples",
        nargs="*",
        type=int,
        default=None,
        help="Sample indices to run. Defaults to all samples.",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=30.0,
        help="Maximum API budget in dollars (default: 30).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="chatgpt",
        help="Model name from the config file (default: chatgpt).",
    )
    args = parser.parse_args()

    method_fns = [METHOD_REGISTRY[m] for m in args.methods]

    samples = args.samples
    if samples is None:
        samples = list(range(100))

    spent = run(
        data_ids=samples,
        methods=method_fns,
        budget=args.budget,
        lm_name=args.model,
        config_path=args.config,
        data_path=args.data,
    )

    logger.info(f"Spent ${spent:.4f} out of ${args.budget:.2f} budget.")


if __name__ == "__main__":
    main()
