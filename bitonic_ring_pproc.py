#!/usr/bin/env python3
"""
Bitonic sort on a p-process one-dimensional ring for n elements, where p < n.

Each process owns a contiguous block of q = n / p elements.  The algorithm first
sorts each local block, then runs bitonic sort over the p process blocks.  A
process-level compare-exchange exchanges whole sorted blocks and performs a
compare-split: one process keeps the q smallest elements and the other keeps the
q largest elements.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from typing import Iterable, List, Sequence


@dataclass
class CommStats:
    process_count: int
    block_size: int
    compare_stages: int = 0
    compare_pairs: int = 0
    neighbor_rounds: int = 0
    block_messages: int = 0
    element_link_transmissions: int = 0


def is_power_of_two(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def parse_values(text: str) -> List[int]:
    values: List[int] = []
    for token in text.replace(",", " ").split():
        values.append(int(token))
    return values


def split_into_blocks(values: Sequence[int], process_count: int) -> List[List[int]]:
    n = len(values)
    block_size = n // process_count
    return [list(values[i * block_size : (i + 1) * block_size]) for i in range(process_count)]


def ring_block_exchange(blocks: Sequence[Sequence[int]], stride: int) -> List[List[int]]:
    """Return the block received by each process from rank xor stride.

    The function simulates stride synchronous nearest-neighbor forwarding steps
    on the ring.  Each message carries one whole process block.
    """

    p = len(blocks)
    received: List[List[int] | None] = [None] * p

    messages = []
    for src, block in enumerate(blocks):
        dst = src ^ stride
        direction = 1 if (src + stride) % p == dst else -1
        messages.append({"pos": src, "payload": list(block), "direction": direction})

    for _ in range(stride):
        for msg in messages:
            msg["pos"] = (msg["pos"] + msg["direction"]) % p

    for msg in messages:
        received[msg["pos"]] = msg["payload"]

    if any(block is None for block in received):
        raise RuntimeError("ring block exchange failed: some process received no block")

    return [list(block) for block in received if block is not None]


def keep_smallest(left: Sequence[int], right: Sequence[int], count: int) -> List[int]:
    result: List[int] = []
    i = 0
    j = 0
    while len(result) < count:
        if j >= len(right) or (i < len(left) and left[i] <= right[j]):
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    return result


def keep_largest(left: Sequence[int], right: Sequence[int], count: int) -> List[int]:
    result: List[int] = []
    i = len(left) - 1
    j = len(right) - 1
    while len(result) < count:
        if j < 0 or (i >= 0 and left[i] >= right[j]):
            result.append(left[i])
            i -= 1
        else:
            result.append(right[j])
            j -= 1
    result.reverse()
    return result


def compare_split(local: Sequence[int], remote: Sequence[int], keep_low: bool) -> List[int]:
    count = len(local)
    if keep_low:
        return keep_smallest(local, remote, count)
    return keep_largest(local, remote, count)


def bitonic_sort_blocks_on_ring(
    data: Iterable[int], process_count: int, verbose: bool = False
) -> tuple[List[int], List[List[int]], CommStats]:
    values = list(data)
    n = len(values)
    p = process_count

    if p >= n:
        raise ValueError("this program is for the case p < n")
    if not is_power_of_two(n):
        raise ValueError("n must be a power of two")
    if not is_power_of_two(p):
        raise ValueError("p must be a power of two")
    if n % p != 0:
        raise ValueError("n must be divisible by p")

    block_size = n // p
    blocks = [sorted(block) for block in split_into_blocks(values, p)]
    stats = CommStats(process_count=p, block_size=block_size)

    if verbose:
        print(f"initial blocks after local sort: {blocks}")

    k = 2
    while k <= p:
        stride = k // 2
        while stride >= 1:
            partner_blocks = ring_block_exchange(blocks, stride)
            next_blocks = [block[:] for block in blocks]

            for rank, block in enumerate(blocks):
                partner = rank ^ stride
                ascending_group = (rank & k) == 0
                lower_rank = rank < partner
                keep_low = lower_rank if ascending_group else not lower_rank
                next_blocks[rank] = compare_split(block, partner_blocks[rank], keep_low)

            blocks = next_blocks

            stats.compare_stages += 1
            stats.compare_pairs += p // 2
            stats.neighbor_rounds += stride
            stats.block_messages += p
            stats.element_link_transmissions += p * block_size * stride

            if verbose:
                print(f"k={k:<3} j={stride:<3}: {blocks}")

            stride //= 2
        k *= 2

    flattened = [value for block in blocks for value in block]
    return flattened, blocks, stats


def load_input(args: argparse.Namespace) -> List[int]:
    if args.data:
        return parse_values(" ".join(args.data))
    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            return parse_values(f.read())
    if args.random:
        rng = random.Random(args.seed)
        return [rng.randint(args.low, args.high) for _ in range(args.random)]
    return [
        83, 12, 57, 4, 91, 33, 26, 70,
        18, 65, 39, 2, 76, 44, 55, 9,
        100, 1, 48, 87, 23, 61, 14, 35,
        68, 29, 94, 6, 52, 41, 73, 20,
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate block bitonic sort for n elements mapped to p<n processes on a 1-D ring."
    )
    parser.add_argument("-p", "--processes", type=int, default=8, help="number of ring processes")
    parser.add_argument("--data", nargs="+", help="input integers, for example: --data 8 3 7 1")
    parser.add_argument("--file", help="path to a whitespace/comma separated input file")
    parser.add_argument("--random", type=int, help="generate this many random integers; must be a power of two")
    parser.add_argument("--seed", type=int, default=2026, help="random seed")
    parser.add_argument("--low", type=int, default=0, help="random lower bound")
    parser.add_argument("--high", type=int, default=999, help="random upper bound")
    parser.add_argument("--verbose", action="store_true", help="print every process-level compare-split stage")
    args = parser.parse_args()

    data = load_input(args)
    sorted_values, blocks, stats = bitonic_sort_blocks_on_ring(data, args.processes, verbose=args.verbose)
    expected = sorted(data)

    print(f"n/elements           : {len(data)}")
    print(f"p/processes          : {args.processes}")
    print(f"block size q=n/p     : {stats.block_size}")
    print(f"input                : {data}")
    print(f"final blocks         : {blocks}")
    print(f"ring bitonic result  : {sorted_values}")
    print(f"python sorted result : {expected}")
    print(f"correct              : {sorted_values == expected}")
    print()
    print("communication statistics")
    print(f"compare stages       : {stats.compare_stages}")
    print(f"compare pairs        : {stats.compare_pairs}")
    print(f"parallel neighbor rounds: {stats.neighbor_rounds}")
    print(f"block messages       : {stats.block_messages}")
    print(f"element link transmissions: {stats.element_link_transmissions}")


if __name__ == "__main__":
    main()
