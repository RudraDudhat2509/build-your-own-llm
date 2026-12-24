"""Marker words such as <bos> and <say>: one id each, never found inside ordinary text."""

from __future__ import annotations

from typing import Callable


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


def decode_with_specials(
    ids: list[int], decode: Callable[[list[int]], str], special_ids: dict[str, int]
) -> str:
    """Turn a list of ids back into text, with every marker shown as its name.

    ids is a list of non-negative ints. decode takes a list of ordinary ids
    and returns their text (for example your tokenizer's decode); it must
    never be given a marker id, and never an empty list. special_ids is a dict
    from marker name to id, as assign_special_ids returns. Returns one string.
    An empty ids gives "". The list passed in is left unchanged.

    Raise ValueError if two names in special_ids share an id.
    """
    id_2_str={i:st for st, i in  special_ids.items()}
    if len(set(special_ids.values()))!=len(special_ids.values()):
        raise ValueError("Duplicate keys")
    res=""
    run=[]
    for i in ids:
        if i in id_2_str:
            if run:
                res+=decode(run)
                run=[]
            res+=id_2_str[i]
        else:
            run.append(i)
    if run:
        return res+decode(run)
    return res
