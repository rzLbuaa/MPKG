"""Command line interface for the course benchmark."""

from __future__ import annotations

import os
import tomllib
from argparse import ArgumentParser
from pathlib import Path

from .experiment import Experiment
from .protocol import DEBUG, MECHANISMS, simplex, variants


def configuration(path=None):
    with Path(path or Path(__file__).with_name("paper.toml")).open("rb") as f:
        cfg = tomllib.load(f)
    for name in ("protocol", "model", "build", "retrieval", "evaluation", "debug", "tuning"):
        if name not in cfg:
            raise ValueError(f"Missing [{name}] section")
    if cfg["build"].get("alignment_threshold", 0.6) != cfg["retrieval"]["alignment"]:
        raise ValueError("Base alignment thresholds must match")
    if cfg["protocol"]["runs"] < 1 or cfg["evaluation"]["raters"] < 1:
        raise ValueError("Run count and rater count must be positive")
    return cfg


def main():
    parser = ArgumentParser(prog="mpkg", description="MPKG-EDU experiments")
    parser.add_argument(
        "stage",
        choices=(
            "plan",
            "all",
            "build",
            "prepare",
            "rank",
            "qa",
            "debug",
            "blind",
            "tune",
            "summarize",
        ),
    )
    parser.add_argument("--data", type=Path, help="private input directory")
    parser.add_argument("--out", type=Path, help="private run directory")
    parser.add_argument(
        "--config", type=Path, help="TOML configuration (defaults to packaged paper.toml)"
    )
    args = parser.parse_args()
    cfg = configuration(args.config)
    if args.stage == "plan":
        print("Rank and QA:", ", ".join((*variants(cfg["retrieval"]), *MECHANISMS)))
        print("Debug:", ", ".join(DEBUG))
        print("Retrieval runs:", cfg["protocol"]["runs"])
        print(
            "Validation configurations:",
            len(list(simplex())) if cfg["tuning"]["enabled"] else "disabled",
        )
        return
    if not args.data or not args.out:
        parser.error("both --data and --out are required")
    os.umask(0o077)
    if cfg["retrieval"]["backend"] == "faiss":
        import faiss

        faiss.omp_set_num_threads(1)
    Experiment(args.data, args.out, cfg).run(args.stage)


if __name__ == "__main__":
    main()
