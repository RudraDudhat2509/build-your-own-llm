"""Teacher-forcing pairs: what the decoder reads, and what it should answer."""

from __future__ import annotations


def make_pair(
    reply_ids: list[int], bos_id: int, eos_id: int
) -> tuple[list[int], list[int]]:
    """Return (decoder_input, labels) for one reply.

    reply_ids is the reply as a list of non-negative ints, possibly empty.
    bos_id and eos_id are the ids of the start and end markers. Both returned
    lists are new lists of the same length. The input list is left unchanged.

    Raise ValueError if bos_id equals eos_id, if either marker id appears
    inside reply_ids, or if any id (marker or reply) is negative.
    """
    if bos_id==eos_id:
        raise ValueError("markers are same, should be different")
    if bos_id in reply_ids or eos_id in reply_ids or any(n<0 for n in list([bos_id]+reply_ids+[eos_id])):
        raise ValueError("Incorrect shape for reply")
    return ([bos_id]+reply_ids,reply_ids+[eos_id])
