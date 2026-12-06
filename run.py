from args import parse_args
from compute_stats import ComputeStats, set_active_stats
from evaluator import CLSEvaluator, SimEvaluator
from evolution import meso_evo
from utils import set_seed


def run(args):
    if args.evo_mode != "meso":
        raise ValueError("This release contains only the MESO optimizer")

    stats = ComputeStats(args)
    set_active_stats(stats)
    try:
        set_seed(args.seed)
        evaluator_cls = {
            "cls": CLSEvaluator,
            "sim": SimEvaluator,
        }[args.task]
        evaluator = evaluator_cls(args)
        evaluator.logger.info("---------------------MESO optimization-------------------")
        return meso_evo(args=args, evaluator=evaluator)
    finally:
        stats.finish()
        stats.save(args.output)


if __name__ == "__main__":
    run(parse_args())
