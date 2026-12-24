"""Marker words such as <bos> and <say>: one id each, never found inside ordinary text."""

from __future__ import annotations


def assign_special_ids(names: list[str], first_id: int) -> dict[str, int]:
    """Give each marker name its own id, counting up from first_id.

    names is a list of strings such as ["<bos>", "<eos>"]; the first name gets
    first_id, the next gets first_id + 1, and so on, in the order given. Returns
    a new dict from name to id. An empty list gives an empty dict. The list
    passed in is left unchanged.

    Raise ValueError if first_id is negative, if any name is an empty string,
    or if the same name appears twice.
    """
    if first_id<0:
        raise ValueError("first id given is negative, expected positive")
    if len(set(names))!=len(names):
        raise ValueError("given list contains duplicates")
    dic={}
    for i,name in enumerate(names):
        if not name:
            raise ValueError("Empty string passed")
        dic[name]=i+first_id
    return dic
