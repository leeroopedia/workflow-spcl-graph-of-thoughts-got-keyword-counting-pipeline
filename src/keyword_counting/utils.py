"""Utility functions for keyword counting data handling."""

from collections import Counter
from typing import Dict, List


def string_to_list(string: str) -> List[str]:
    """
    Convert a list encoded inside a string into a Python list of string elements.

    :param string: Input string containing a list, e.g. "['USA', 'France']".
    :type string: str
    :return: List of string elements.
    :rtype: List[str]
    :raises AssertionError: If input string does not contain a list.
    """
    assert string[0] == "[" and string[-1] == "]", "String is not a list."
    return [
        item.strip().replace("'", "").replace('"', "")
        for item in string[1:-1].split(", ")
    ]


def list_to_freq_dict(lst: List[str]) -> Dict[str, int]:
    """
    Convert a list of string elements into a frequency dictionary.

    :param lst: List of string elements.
    :type lst: List[str]
    :return: Frequency dictionary of string elements.
    :rtype: Dict[str, int]
    """
    return dict(Counter(lst))
