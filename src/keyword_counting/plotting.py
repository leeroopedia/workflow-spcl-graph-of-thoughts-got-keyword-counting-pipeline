"""
Result visualization for keyword counting benchmarks.

Produces boxplot comparisons of error counts and costs across reasoning methods.
"""

import json
import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt


def get_complete_results(base_directory: str) -> Dict:
    """
    Load all JSON result files from a results directory.

    :param base_directory: Path to results directory containing method subdirectories.
    :return: Dictionary mapping method names to lists of result data.
    """
    results_complete = {}
    for folder_name in os.listdir(base_directory):
        folder_path = os.path.join(base_directory, folder_name)
        if os.path.isdir(folder_path):
            results_complete[folder_name] = []
            for file_name in os.listdir(folder_path):
                if file_name.endswith(".json"):
                    file_path = os.path.join(folder_path, file_name)
                    with open(file_path, "r") as f:
                        data = json.load(f)
                        results_complete[folder_name].append(
                            {"key": int(file_name.split(".")[0]), "data": data}
                        )
        for key in results_complete.keys():
            results_complete[key] = sorted(
                results_complete[key], key=lambda x: x["key"]
            )
    return results_complete


def get_final_scores(results_complete: Dict) -> Dict:
    """
    Extract final scores, solve status, and cost from complete results.

    :param results_complete: Output from get_complete_results().
    :return: Dictionary mapping method names to lists of [key, score, solved, prompt_tokens, completion_tokens, cost].
    """
    scores = {}
    for method in results_complete.keys():
        scores[method] = []
        for result in results_complete[method]:
            score = 100
            solved = False
            cost = 1
            prompt_tokens = 0
            completion_tokens = 0
            for op in result["data"]:
                if "operation" in op and op["operation"] == "ground_truth_evaluator":
                    try:
                        score = min(op["scores"])
                        solved = any(op["problem_solved"])
                    except Exception:
                        continue
                if "cost" in op:
                    cost = op["cost"]
                    prompt_tokens = op["prompt_tokens"]
                    completion_tokens = op["completion_tokens"]
            scores[method].append(
                [result["key"], score, solved, prompt_tokens, completion_tokens, cost]
            )
        scores[method] = sorted(scores[method], key=lambda x: x[0])
    return scores


def get_plotting_data(base_directory: str) -> Dict:
    """
    Prepare data for plotting from a results directory.

    :param base_directory: Path to results directory.
    :return: Dictionary with scores, solved counts, and costs per method.
    """
    results_complete = get_complete_results(base_directory)
    scores = get_final_scores(results_complete)
    results_plotting = {
        method: {
            "scores": [x[1] for x in scores[method]],
            "solved": sum([1 for x in scores[method] if x[2]]),
            "costs": [x[5] for x in scores[method]],
        }
        for method in scores.keys()
    }
    return results_plotting


def plot_results(
    results: Dict,
    methods_order: Optional[List[str]] = None,
    model: str = "GPT-3.5",
    y_lower: int = 0,
    y_upper: int = 40,
    cost_upper: float = 1.8,
    display_solved: bool = True,
    annotation_offset: float = 1,
    display_left_ylabel: bool = False,
    display_right_ylabel: bool = False,
    output_path: Optional[str] = None,
) -> None:
    """
    Generate a boxplot comparing methods on error count and cost.

    :param results: Plotting data from get_plotting_data().
    :param methods_order: Order of methods to display.
    :param model: Model name for the plot title.
    :param y_lower: Lower y-axis limit for error count.
    :param y_upper: Upper y-axis limit for error count.
    :param cost_upper: Upper y-axis limit for cost.
    :param display_solved: Whether to display solved counts above boxes.
    :param annotation_offset: Vertical offset for solved count annotations.
    :param display_left_ylabel: Whether to display the left y-axis label.
    :param display_right_ylabel: Whether to display the right y-axis label.
    :param output_path: Output file path. If None, auto-generated from model name.
    """
    if methods_order is None:
        methods_order = ["io", "cot", "tot", "tot2", "got4", "got8", "gotx"]
    methods_order = [method for method in methods_order if method in results]

    scores_ordered = [
        [score for score in results[method]["scores"] if score != 100 and score != 300]
        for method in methods_order
    ]
    total_costs = [sum(results[method]["costs"]) for method in methods_order]

    fig, ax = plt.subplots(dpi=150, figsize=(3.75, 4))

    positions = range(1, len(methods_order) + 1)
    ax.boxplot(scores_ordered, positions=positions)

    fig_fontsize = 12

    methods_labels = ["IO", "CoT", "ToT", "ToT2", "GoT4", "GoT8", "GoTx"]
    ax.set_xticks(range(1, len(methods_order) + 1))
    ax.set_xticklabels(methods_labels[: len(methods_order)], fontsize=10)
    ax.set_ylim(y_lower, (y_upper + 2) if display_solved else y_upper + 1)
    plt.yticks(fontsize=fig_fontsize)
    if display_left_ylabel:
        ax.set_ylabel("Number of errors; the lower the better", fontsize=fig_fontsize)

    ax.set_title("Keyword Counting")

    ax2 = ax.twinx()
    ax2.bar(positions, total_costs, alpha=0.5, color="blue", label="Total Cost ($)")
    ax2.yaxis.set_tick_params(colors="#1919ff", labelsize=fig_fontsize)
    ax2.set_ylim(0, cost_upper)
    number_of_ticks = len(ax.get_yticks())
    tick_interval = cost_upper / (number_of_ticks)
    ax2_ticks = [tick_interval * i for i in range(number_of_ticks)]
    ax2.set_yticks(ax2_ticks)

    if display_right_ylabel:
        ax2.set_ylabel(
            "Total Cost ($); the lower the better",
            color="#1919ff",
            fontsize=fig_fontsize,
        )

    if display_solved:
        annotation_height = y_upper + annotation_offset
        count = 1
        for method in methods_order:
            if method not in results:
                continue
            solved = results[method]["solved"]
            ax.text(
                count,
                annotation_height,
                f"{solved}",
                ha="center",
                va="bottom",
                fontsize=fig_fontsize,
            )
            count += 1

    if output_path is None:
        model_slug = model.replace(".", "").replace("-", "").lower()
        output_path = f"keyword_counting_{model_slug}.pdf"
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {output_path}")
