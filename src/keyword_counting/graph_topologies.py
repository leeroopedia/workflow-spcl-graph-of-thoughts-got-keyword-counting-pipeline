"""
Graph of Operations topologies for keyword counting.

Defines 7 reasoning approaches:
- IO:   Single-pass input-output
- CoT:  Chain-of-thought with paragraph decomposition in prompt
- ToT:  Tree of Thoughts (wide tree, few levels)
- ToT2: Tree of Thoughts (narrow tree, more levels)
- GoT4: Graph of Thoughts with 4-paragraph decomposition
- GoT8: Graph of Thoughts with 8-paragraph decomposition
- GoTx: Graph of Thoughts with sentence-level decomposition
"""

from functools import partial
from typing import List

from graph_of_thoughts import operations

from .scoring import num_errors, test_keyword_counting, valid_aggregation


def io(all_potential_countries: List[str]) -> operations.GraphOfOperations:
    """
    IO method: single Generate -> Score -> GroundTruth.

    :param all_potential_countries: List of all possible country keywords.
    :return: Graph of Operations for the IO approach.
    """
    operations_graph = operations.GraphOfOperations()

    operations_graph.append_operation(operations.Generate(1, 1))
    operations_graph.append_operation(
        operations.Score(1, False, partial(num_errors, all_potential_countries))
    )
    operations_graph.append_operation(operations.GroundTruth(test_keyword_counting))

    return operations_graph


def cot(all_potential_countries: List[str]) -> operations.GraphOfOperations:
    """
    CoT method: single Generate (with CoT prompt) -> Score -> GroundTruth.

    :param all_potential_countries: List of all possible country keywords.
    :return: Graph of Operations for the CoT approach.
    """
    operations_graph = operations.GraphOfOperations()

    operations_graph.append_operation(operations.Generate(1, 1))
    operations_graph.append_operation(
        operations.Score(1, False, partial(num_errors, all_potential_countries))
    )
    operations_graph.append_operation(operations.GroundTruth(test_keyword_counting))

    return operations_graph


def tot(all_potential_countries: List[str]) -> operations.GraphOfOperations:
    """
    ToT method: wide tree (20 branches per level, 4 improvement rounds).

    :param all_potential_countries: List of all possible country keywords.
    :return: Graph of Operations for the ToT approach.
    """
    operations_graph = operations.GraphOfOperations()

    operations_graph.append_operation(operations.Generate(1, 20))
    operations_graph.append_operation(
        operations.Score(1, False, partial(num_errors, all_potential_countries))
    )
    keep_best_1 = operations.KeepBestN(1, False)
    operations_graph.append_operation(keep_best_1)

    for _ in range(3):
        operations_graph.append_operation(operations.Generate(1, 20))
        operations_graph.append_operation(
            operations.Score(1, False, partial(num_errors, all_potential_countries))
        )
        keep_best_2 = operations.KeepBestN(1, False)
        keep_best_2.add_predecessor(keep_best_1)
        operations_graph.append_operation(keep_best_2)
        keep_best_1 = keep_best_2

    operations_graph.append_operation(operations.KeepBestN(1, False))
    operations_graph.append_operation(operations.GroundTruth(test_keyword_counting))

    return operations_graph


def tot2(all_potential_countries: List[str]) -> operations.GraphOfOperations:
    """
    ToT2 method: narrow tree (10 branches per level, 6 improvement rounds).

    :param all_potential_countries: List of all possible country keywords.
    :return: Graph of Operations for the ToT2 approach.
    """
    operations_graph = operations.GraphOfOperations()

    operations_graph.append_operation(operations.Generate(1, 10))
    operations_graph.append_operation(
        operations.Score(1, False, partial(num_errors, all_potential_countries))
    )
    keep_best_1 = operations.KeepBestN(1, False)
    operations_graph.append_operation(keep_best_1)

    for _ in range(5):
        operations_graph.append_operation(operations.Generate(1, 10))
        operations_graph.append_operation(
            operations.Score(1, False, partial(num_errors, all_potential_countries))
        )
        keep_best_2 = operations.KeepBestN(1, False)
        keep_best_2.add_predecessor(keep_best_1)
        operations_graph.append_operation(keep_best_2)
        keep_best_1 = keep_best_2

    operations_graph.append_operation(operations.KeepBestN(1, False))
    operations_graph.append_operation(operations.GroundTruth(test_keyword_counting))

    return operations_graph


def _build_got_graph(
    all_potential_countries: List[str],
    num_parts: int,
    part_prefix: str,
) -> operations.GraphOfOperations:
    """
    Build a GoT graph that splits text into parts, counts keywords in each
    part independently, and aggregates results in a binary tree with validation.

    :param all_potential_countries: List of all possible country keywords.
    :param num_parts: Number of parts to split the text into.
    :param part_prefix: Prefix for part identifiers ("Paragraph" or "Sentence").
    :return: Configured Graph of Operations.
    """
    operations_graph = operations.GraphOfOperations()

    sub_texts = operations.Generate(1, 1)
    operations_graph.append_operation(sub_texts)
    sub_paragraphs = []

    for i in range(1, num_parts + 1):
        part_id = f"{part_prefix} {i}"
        sub_text = operations.Selector(
            lambda thoughts, list_id=part_id: [
                thought for thought in thoughts if thought.state["part"] == list_id
            ]
        )
        sub_text.add_predecessor(sub_texts)
        operations_graph.add_operation(sub_text)
        count_sub_text = operations.Generate(1, 10)
        count_sub_text.add_predecessor(sub_text)
        operations_graph.add_operation(count_sub_text)
        score_sub_text = operations.Score(
            1, False, partial(num_errors, all_potential_countries)
        )
        score_sub_text.add_predecessor(count_sub_text)
        operations_graph.add_operation(score_sub_text)
        keep_best_sub_text = operations.KeepBestN(1, False)
        keep_best_sub_text.add_predecessor(score_sub_text)
        operations_graph.add_operation(keep_best_sub_text)

        sub_paragraphs.append(keep_best_sub_text)

    # Hierarchical pairwise aggregation
    while len(sub_paragraphs) > 1:
        new_sub_paragraphs = []
        for i in range(0, len(sub_paragraphs), 2):
            aggregate = operations.Aggregate(3)
            aggregate.add_predecessor(sub_paragraphs[i])
            aggregate.add_predecessor(sub_paragraphs[i + 1])
            operations_graph.add_operation(aggregate)
            val_im_aggregate = operations.ValidateAndImprove(
                1, True, 3, valid_aggregation
            )
            val_im_aggregate.add_predecessor(aggregate)
            operations_graph.add_operation(val_im_aggregate)
            score_aggregate = operations.Score(
                1, False, partial(num_errors, all_potential_countries)
            )
            score_aggregate.add_predecessor(val_im_aggregate)
            operations_graph.add_operation(score_aggregate)
            keep_best_aggregate = operations.KeepBestN(1, False)
            keep_best_aggregate.add_predecessor(score_aggregate)
            operations_graph.add_operation(keep_best_aggregate)
            new_sub_paragraphs.append(keep_best_aggregate)
        sub_paragraphs = new_sub_paragraphs

    operations_graph.append_operation(operations.GroundTruth(test_keyword_counting))

    return operations_graph


def got4(all_potential_countries: List[str]) -> operations.GraphOfOperations:
    """
    GoT4 method: split text into 4 paragraphs, count independently, aggregate.

    :param all_potential_countries: List of all possible country keywords.
    :return: Graph of Operations for the GoT4 approach.
    """
    return _build_got_graph(all_potential_countries, 4, "Paragraph")


def got8(all_potential_countries: List[str]) -> operations.GraphOfOperations:
    """
    GoT8 method: split text into 8 paragraphs, count independently, aggregate.

    :param all_potential_countries: List of all possible country keywords.
    :return: Graph of Operations for the GoT8 approach.
    """
    return _build_got_graph(all_potential_countries, 8, "Paragraph")


def gotx(all_potential_countries: List[str]) -> operations.GraphOfOperations:
    """
    GoTx method: split text into individual sentences (up to 32), count, aggregate.

    :param all_potential_countries: List of all possible country keywords.
    :return: Graph of Operations for the GoTx approach.
    """
    return _build_got_graph(all_potential_countries, 32, "Sentence")
