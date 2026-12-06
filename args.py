"""Command-line configuration for the MESO prompt optimizer."""

import argparse


def parse_args():
    parser = argparse.ArgumentParser(
        description="Elite-centroid-guided MESO prompt optimization"
    )
    parser.add_argument("--task", choices=["cls", "sim"], default="cls")
    parser.add_argument("--dataset", default="sst2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample_num", type=int, default=200)
    parser.add_argument("--demon", type=int, choices=[0, 1], default=1)
    parser.add_argument("--dev_file", default=None)
    parser.add_argument("--test_file", default=None)
    parser.add_argument("--language_model", default="qwen")
    parser.add_argument("--llm_type", choices=["davinci", "turbo", "gpt4", "local"], default="local")
    parser.add_argument("--local_model_path", default=None)
    parser.add_argument("--position", choices=["pre", "icl", "demon"], default="pre")
    parser.add_argument("--evo_mode", choices=["meso"], default="meso")
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--popsize", type=int, default=10)
    parser.add_argument(
        "--optimization_candidate_budget",
        type=int,
        default=0,
        help="Maximum number of optimization candidates; 0 means unlimited",
    )
    parser.add_argument("--meso_elite_frac", type=float, default=0.3)
    parser.add_argument("--meso_elite_rounding", choices=["ceil", "floor", "round"], default="ceil")
    parser.add_argument("--meso_alpha", type=float, default=0.5)
    parser.add_argument("--meso_beta", type=float, default=0.1)
    parser.add_argument("--meso_prob", type=float, default=0.3)
    parser.add_argument("--meso_scope", choices=["all", "non_elite"], default="all")
    parser.add_argument("--meso_min_improvement", type=float, default=0.0)
    parser.add_argument("--cache_path", default=None)
    parser.add_argument("--initial_mode", choices=["topk", "bottomk", "randomk"], default="topk")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--output", default="./outputs")
    parser.add_argument("--prompt_num", type=int, default=0)
    parser.add_argument("--write_step", type=int, default=1)
    parser.add_argument("--test_sample_num", type=int, default=None)
    return parser.parse_args()
