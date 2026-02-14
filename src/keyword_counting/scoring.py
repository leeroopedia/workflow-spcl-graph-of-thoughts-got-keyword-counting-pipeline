"""Scoring and validation functions for keyword counting."""

import json
from typing import Dict, List

from .utils import string_to_list, list_to_freq_dict


def valid_aggregation(state: Dict) -> bool:
    """
    Determine whether the aggregation of two intermediate solutions is valid.

    Checks that the merged frequency dictionary has the correct keys (union of both
    input dictionaries) and that each frequency equals the sum of both inputs.

    :param state: Thought state resulting from an aggregation of thoughts.
    :type state: Dict
    :return: Whether the aggregation produced valid results.
    :rtype: bool
    """
    aggr1 = json.loads(state["aggr1"])
    aggr2 = json.loads(state["aggr2"])
    current = json.loads(state["current"])

    if set(aggr1.keys()) | set(aggr2.keys()) != set(current.keys()):
        return False

    for country in current.keys():
        aggr1_freq = aggr1[country] if country in aggr1.keys() else 0
        aggr2_freq = aggr2[country] if country in aggr2.keys() else 0
        if aggr1_freq + aggr2_freq != current[country]:
            return False

    return True


def num_errors(all_possible_countries: List[str], state: Dict) -> float:
    """
    Count the number of frequency errors in a thought state (serves as score).

    When evaluating a sub-text (partial passage), the ground truth is computed
    locally by counting country occurrences in the sub-text. Otherwise, the
    ground truth comes from the dataset.

    :param all_possible_countries: List of all possible country keywords.
    :type all_possible_countries: List[str]
    :param state: Thought state to be scored.
    :type state: Dict
    :return: Number of errors (lower is better).
    :rtype: float
    """
    try:
        if (
            "sub_text" in state
            and (state["sub_text"] != "" or state["current"] == "{}")
            and len(state["sub_text"]) < len(state["original"]) * 0.75
        ):
            text = state["sub_text"]
            correct_freq_dict = dict()
            for country in all_possible_countries:
                num_occurrences = text.count(country)
                correct_freq_dict[country] = num_occurrences
        else:
            correct_freq_dict = list_to_freq_dict(string_to_list(state["ground_truth"]))
        current_freq_dict = json.loads(state["current"])
        countries_not_in_current = set(correct_freq_dict.keys()) - set(
            current_freq_dict.keys()
        )
        countries_not_in_correct = set(current_freq_dict.keys()) - set(
            correct_freq_dict.keys()
        )
        num_err = 0
        for country in countries_not_in_current:
            num_err += abs(correct_freq_dict[country])
        for country in countries_not_in_correct:
            num_err += abs(current_freq_dict[country])
        for country in set(correct_freq_dict.keys()) & set(current_freq_dict.keys()):
            num_err += abs(correct_freq_dict[country] - current_freq_dict[country])
        return num_err
    except Exception:
        return 100


def test_keyword_counting(state: Dict) -> bool:
    """
    Test whether the final solution matches the ground truth exactly.

    :param state: Thought state that represents the final solution.
    :type state: Dict
    :return: Whether the solution matches the ground truth.
    :rtype: bool
    """
    try:
        ground_truth = state["ground_truth"]
        correct_freq_dict = list_to_freq_dict(string_to_list(ground_truth))
        current_freq_dict = json.loads(state["current"])
        if set(correct_freq_dict.keys()) != set(current_freq_dict.keys()):
            return False
        for key in correct_freq_dict.keys():
            if correct_freq_dict[key] != current_freq_dict[key]:
                return False
        return True
    except Exception:
        return False
