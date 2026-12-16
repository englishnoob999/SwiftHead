"""Shape buckets for the persistent throughput benchmark (no CUDA dependency)."""
from bisect import bisect_left


def bucket_sizes(max_rows):
    if max_rows < 1:
        raise ValueError('positive maximum required')
    # Exact decode/head shapes at low M; larger capacities share graphs.
    sizes = list(range(1, min(32, max_rows) + 1))
    while sizes[-1] < max_rows:
        sizes.append(min(max_rows, 2 * sizes[-1]))
    return sizes


def bucket_for(rows, sizes):
    i = bisect_left(sizes, rows)
    return sizes[i] if i < len(sizes) else None


def capture_config(max_batch):
    # V2: decode sizes count requests, not verification logits.
    return dict(decode_cudagraph_capture_request_sizes=bucket_sizes(max_batch),
                prefill_cudagraph_capture_token_sizes=[128, 256, 512, 1024])
