"""Conversations to ids: each turn is a marker id followed by its text as ordinary ids."""

from __future__ import annotations

from typing import Callable


def render_turns(
    turns: list[tuple[str, str]],
    encode: Callable[[str], list[int]],
    special_ids: dict[str, int],
) -> list[int]:
    """Turn a list of (marker name, text) pairs into one flat list of ids.

    turns is a list of pairs such as ("<user>", "remind me at 5pm"). encode
    takes a string and returns its ordinary ids (for example your tokenizer's
    encode). special_ids is a dict from marker name to id, as assign_special_ids
    returns. Returns a new list of ints. An empty turns gives []. The inputs
    are left unchanged.

    Raise ValueError if any marker name is not a key of special_ids.
    """
    ans=[]
    for marker,string in turns:
        if marker not in special_ids:
            raise ValueError("Unknown Marker")
        ans.append(special_ids[marker])
        ans.extend(encode(string))
    return ans

