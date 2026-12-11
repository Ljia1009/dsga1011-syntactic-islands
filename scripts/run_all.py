"""End-to-end orchestrator running Stages 1, 2A, 3.1, 3.2, and 3.3."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import (
    run_stage1_dataset,
    run_stage2_comparison,
    run_stage2a_localization,
    run_stage3_1_topk,
    run_stage3_2_mechanisms,
    run_stage3_3_transfer,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Adjunct Island Mechanistic Pipeline")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["1", "2a", "2comp", "3.1", "3.2", "3.3"],
        choices=["1", "2a", "2comp", "3.1", "3.2", "3.3"],
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    t0 = time.time()
    for st in args.stages:
        st_t0 = time.time()
        print(f"\n{'='*70}\nRUNNING STAGE {st}\n{'='*70}")
        if st == "1":
            run_stage1_dataset.run(batch_size=args.batch_size, device=args.device)
        elif st == "2a":
            run_stage2a_localization.run(batch_size=args.batch_size, device=args.device)
        elif st == "2comp":
            run_stage2_comparison.run(batch_size=args.batch_size, device=args.device)
        elif st == "3.1":
            run_stage3_1_topk.run(batch_size=args.batch_size, device=args.device)
        elif st == "3.2":
            run_stage3_2_mechanisms.run(batch_size=args.batch_size, device=args.device)
        elif st == "3.3":
            run_stage3_3_transfer.run(batch_size=args.batch_size, device=args.device)
        print(f"--- Finished Stage {st} in {time.time() - st_t0:.1f}s ---")

    print(f"\nAll requested stages {args.stages} completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
