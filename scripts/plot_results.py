#!/usr/bin/env python3
"""
Generate comparison plots from benchmark results.

Usage:
    python scripts/plot_results.py --results-dir results/chatgpt_io-cot-got4_2024-01-01_12-00-00/
    python scripts/plot_results.py --results-dir results/latest/ --model GPT-4 --output keyword_counting_gpt4.pdf
    python scripts/plot_results.py --help
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from keyword_counting.plotting import get_plotting_data, plot_results


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        required=True,
        help="Path to the results directory containing method subdirectories.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="GPT-3.5",
        help="Model name for the plot title (default: GPT-3.5).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path for the plot (default: auto-generated).",
    )
    parser.add_argument(
        "--y-upper",
        type=int,
        default=35,
        help="Upper y-axis limit for error count (default: 35).",
    )
    parser.add_argument(
        "--cost-upper",
        type=float,
        default=9.0,
        help="Upper y-axis limit for cost (default: 9.0).",
    )
    args = parser.parse_args()

    data = get_plotting_data(args.results_dir)

    plot_results(
        data,
        model=args.model,
        y_upper=args.y_upper,
        cost_upper=args.cost_upper,
        display_solved=True,
        annotation_offset=-0.3,
        display_left_ylabel=True,
        display_right_ylabel=True,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
