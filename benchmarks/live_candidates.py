"""Vocabulary-sharded SwiftHead candidates and the vLLM verifier's logits."""
import torch


def vocab_partition(vocab_size, storage_rows, rank, world_size, budget):
    """Base vocabulary occupies a contiguous prefix of each vLLM shard."""
    start = rank * storage_rows
    valid_rows = min(storage_rows, vocab_size - start)
    smallest_shard = vocab_size - (world_size - 1) * storage_rows
    if not 0 < smallest_shard <= storage_rows or not 0 <= rank < world_size:
        raise ValueError("unsupported vocabulary partition")
    if budget < 1:
        raise ValueError("candidate budget must be positive")
    # All ranks must submit the same width, including the final padded rank.
    return start, valid_rows, min(budget, smallest_shard)


def gather_candidates(values, ids, start, group):
    """Gather equal-width, disjoint shortlists in global token-ID space."""
    ids = ids.to(torch.int32) + start
    if group.world_size > 1:
        values = group.all_gather(values, dim=-1)
        ids = group.all_gather(ids, dim=-1)
    return values, ids


def greedy_candidate(values, ids):
    """Keep the shard winner, breaking equal scores by lowest token ID."""
    best = values.amax(dim=1, keepdim=True)
    winner = ids.masked_fill(values != best, torch.iinfo(ids.dtype).max)
    return best, winner.amin(dim=1, keepdim=True)


def verifier_logits(values, ids, vocab_size):
    """Present compact target scores in the native verifier's vocabulary layout."""
    logits = values.new_full((values.shape[0], vocab_size), -torch.inf)
    return logits.scatter_(1, ids.long(), values)


def gather_greedy_candidates(values, ids, start, group):
    """One FP32 score/ID pair per row per rank. Valid vocab IDs < 2**24.

    Unlike gathering all shortlists this has identical payload shape even
    when ranks select different local backends. NaNs are treated as -inf.
    No host reads, so the operation can be captured by vLLM's TP graph.
    """
    scores, local = greedy_candidate(values.masked_fill(values.isnan(), -torch.inf), ids)
    global_ids = local.to(torch.int32) + start
    if group is None or group.world_size == 1:
        return scores, global_ids
    pair = torch.cat((scores.float(), global_ids.float()), dim=1).contiguous()
    gathered = group.all_gather(pair, dim=1).reshape(len(values), group.world_size, 2)
    return gathered[:, :, 0].to(values.dtype).contiguous(), gathered[:, :, 1].to(torch.int32).contiguous()
