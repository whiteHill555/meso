"""Final evaluation helper for prompts produced by MESO."""

from compute_stats import get_active_stats, stats_context
from utils import load_cls_data


def evaluate_optimized_prompt(population, pop_marks, out_path, evaluator, args):
    """Evaluate selected MESO prompts on the held-out data."""
    with open(out_path, "w", encoding="utf-8") as handle:
        rows = []
        if args.task == "cls":
            eval_src, eval_tgt = load_cls_data(evaluator.verbalizers, args.test_file)
        else:
            eval_src, eval_tgt = evaluator.test_src, evaluator.test_tgt

        for prompt, mark in zip(population, pop_marks):
            stats = get_active_stats()
            if stats is not None:
                stats.end_phase("optimization")
                stats.start_phase("final_test")
            try:
                with stats_context(phase="final_test", call_type="task_evaluation"):
                    result = evaluator.forward(prompt, eval_src, eval_tgt)
            finally:
                if stats is not None:
                    stats.end_phase("final_test")
                    stats.start_phase("optimization")

            score_text = "\t".join(repr(value) for value in result["scores"])
            score = float(result["scores"][-1])
            rows.append((score, prompt, mark, score_text))
            handle.write(f"{mark}\t{prompt}\t{score_text}\n")

        rows.sort(key=lambda row: row[0], reverse=True)
        handle.write("\n----------sorted results----------\n")
        for score, prompt, mark, score_text in rows:
            handle.write(f"{mark}\t{prompt}\t{score_text}\n")

    return rows[0][0], rows[0][1]
