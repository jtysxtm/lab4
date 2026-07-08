#!/usr/bin/env python3
"""
Bitonic sort on a logical one-dimensional ring with n processes and n elements.

Each logical process Pi owns one element.  A compare-exchange stage with stride j
is implemented as j synchronous nearest-neighbor forwarding steps on the ring,
so all pairs at the same stride are communicated in one batch.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from typing import Iterable, List, Sequence


@dataclass
class CommStats:
    compare_stages: int = 0
    compare_pairs: int = 0
    neighbor_rounds: int = 0
    link_transmissions: int = 0


def is_power_of_two(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def parse_values(text: str) -> List[int]:
    values: List[int] = []
    for token in text.replace(",", " ").split():
        values.append(int(token))
    return values


def ring_partner_exchange(values: Sequence[int], stride: int) -> List[int]:
    """Return the value received by each process from its bitonic partner.

    For stride j, Pi communicates with P(i xor j).  Because j is a power of two,
    the two processes are exactly j positions apart on the ring.  The function
    simulates j synchronous nearest-neighbor forwarding steps rather than using
    a direct long-distance exchange.
    """

    n = len(values)
    received = [None] * n

    messages = []
    for src, value in enumerate(values):
        dst = src ^ stride
        direction = 1 if (src + stride) % n == dst else -1
        messages.append({"pos": src, "value": value, "direction": direction})

    for _ in range(stride):
        for msg in messages:
            msg["pos"] = (msg["pos"] + msg["direction"]) % n

    for msg in messages:
        received[msg["pos"]] = msg["value"]

    if any(value is None for value in received):
        raise RuntimeError("ring exchange failed: some process received no value")

    return [int(value) for value in received]


def bitonic_sort_on_ring(data: Iterable[int], verbose: bool = False) -> tuple[List[int], CommStats]:
    values = list(data)
    n = len(values)
    if not is_power_of_two(n):
        raise ValueError("the number of elements/processes n must be a power of two")

    stats = CommStats()
    if verbose:
        print(f"initial : {values}")

    k = 2
    while k <= n:
        stride = k // 2
        while stride >= 1:
            partner_values = ring_partner_exchange(values, stride)
            next_values = values[:]

            for pid, value in enumerate(values):
                partner = pid ^ stride
                ascending_group = (pid & k) == 0
                lower_pid = pid < partner

                if ascending_group:
                    next_values[pid] = min(value, partner_values[pid]) if lower_pid else max(value, partner_values[pid])
                else:
                    next_values[pid] = max(value, partner_values[pid]) if lower_pid else min(value, partner_values[pid])

            values = next_values

            stats.compare_stages += 1
            stats.compare_pairs += n // 2
            stats.neighbor_rounds += stride
            stats.link_transmissions += n * stride

            if verbose:
                print(f"k={k:<3} j={stride:<3}: {values}")

            stride //= 2
        k *= 2

    return values, stats


def load_input(args: argparse.Namespace) -> List[int]:
    if args.data:
        return parse_values(" ".join(args.data))
    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            return parse_values(f.read())
    if args.random:
        rng = random.Random(args.seed)
        return [rng.randint(args.low, args.high) for _ in range(args.random)]
    return [19, 2, 31, 7, 11, 23, 5, 17, 29, 3, 13, 37, 0, 41, 9, 27]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate bitonic sort for n elements mapped to n logical processes on a 1-D ring."
    )
    parser.add_argument("--data", nargs="+", help="input integers, for example: --data 8 3 7 1")
    parser.add_argument("--file", help="path to a whitespace/comma separated input file")
    parser.add_argument("--random", type=int, help="generate this many random integers; must be a power of two")
    parser.add_argument("--seed", type=int, default=2026, help="random seed")
    parser.add_argument("--low", type=int, default=0, help="random lower bound")
    parser.add_argument("--high", type=int, default=999, help="random upper bound")
    parser.add_argument("--verbose", action="store_true", help="print every compare-exchange stage")
    args = parser.parse_args()

    data = load_input(args)
    sorted_values, stats = bitonic_sort_on_ring(data, verbose=args.verbose)
    expected = sorted(data)

    print(f"n/processes          : {len(data)}")
    print(f"input                : {data}")
    print(f"ring bitonic result  : {sorted_values}")
    print(f"python sorted result : {expected}")
    print(f"correct              : {sorted_values == expected}")
    print()
    print("communication statistics")
    print(f"compare stages       : {stats.compare_stages}")
    print(f"compare pairs        : {stats.compare_pairs}")
    print(f"parallel neighbor rounds: {stats.neighbor_rounds}")
    print(f"total link transmissions: {stats.link_transmissions}")


if __name__ == "__main__":
    main()
