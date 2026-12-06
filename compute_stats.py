"""Runtime accounting for prompt-optimization experiments.

The counters distinguish prompt-generation LLM calls from task-evaluation
inference calls.  The module uses a process-local active collector so the
existing algorithm interfaces do not need to carry a statistics object.
"""

import csv
import json
import os
import time
from contextlib import contextmanager
from datetime import datetime


_ACTIVE_STATS = None
_CONTEXT = {
    "phase": "setup",
    "call_type": "unclassified",
}


def set_active_stats(stats):
    global _ACTIVE_STATS
    _ACTIVE_STATS = stats


def get_active_stats():
    return _ACTIVE_STATS


def set_call_context(phase=None, call_type=None):
    if phase is not None:
        _CONTEXT["phase"] = phase
    if call_type is not None:
        _CONTEXT["call_type"] = call_type


def get_call_context():
    return dict(_CONTEXT)


@contextmanager
def stats_context(phase=None, call_type=None):
    previous = dict(_CONTEXT)
    set_call_context(phase=phase, call_type=call_type)
    try:
        yield
    finally:
        _CONTEXT.clear()
        _CONTEXT.update(previous)


class ComputeStats:
    """Collect calls, tokens, cache information and wall-clock timings."""

    def __init__(self, args):
        self.args = dict(vars(args))
        self.started_at = datetime.now().isoformat(timespec="seconds")
        self._start = time.perf_counter()
        self._phase_starts = {}
        self.phase_times = {}
        self.phase_stats = {}
        self.model_loading_time = 0.0
        self.finished_at = None
        self.total_runtime = None

        self.summary = {
            "generation_calls": 0,
            "generation_input_tokens": 0,
            "generation_output_tokens": 0,
            "generation_total_tokens": 0,
            "evaluation_requests": 0,
            "evaluation_requested_examples": 0,
            "evaluation_inference_calls": 0,
            "evaluation_input_tokens": 0,
            "evaluation_output_tokens": 0,
            "evaluation_total_tokens": 0,
            "evaluation_cache_hits": 0,
            "evaluation_cache_misses": 0,
            "initial_candidates_loaded": 0,
            "initial_candidates_generated": 0,
            "initial_candidates_evaluated": 0,
            "initial_candidates_selected": 0,
            "initial_selection_time": 0.0,
            "warmup_calls": 0,
            "model_loading_time": 0.0,
            "initialization_time": 0.0,
            "optimization_time": 0.0,
            "final_test_time": 0.0,
            "total_runtime": 0.0,
        }

    def _phase_bucket(self, phase=None):
        phase = phase or _CONTEXT["phase"]
        if phase not in self.phase_stats:
            self.phase_stats[phase] = {
                "generation_calls": 0,
                "generation_input_tokens": 0,
                "generation_output_tokens": 0,
                "generation_total_tokens": 0,
                "evaluation_requests": 0,
                "evaluation_requested_examples": 0,
                "evaluation_inference_calls": 0,
                "evaluation_input_tokens": 0,
                "evaluation_output_tokens": 0,
                "evaluation_total_tokens": 0,
                "cache_hits": 0,
                "cache_misses": 0,
            }
        return self.phase_stats[phase]

    def start_phase(self, phase):
        self._phase_starts[phase] = time.perf_counter()

    def end_phase(self, phase):
        start = self._phase_starts.pop(phase, None)
        if start is None:
            return 0.0
        elapsed = time.perf_counter() - start
        total = self.phase_times.get(phase, 0.0) + elapsed
        self.phase_times[phase] = total
        summary_key = f"{phase}_time"
        if summary_key in self.summary:
            self.summary[summary_key] = total
        return elapsed

    def record_llm_call(self, input_tokens, output_tokens, elapsed, call_type=None, phase=None):
        call_type = call_type or _CONTEXT["call_type"]
        phase = phase or _CONTEXT["phase"]
        bucket = self._phase_bucket(phase)
        input_tokens = int(input_tokens or 0)
        output_tokens = int(output_tokens or 0)
        elapsed = float(elapsed or 0.0)

        if call_type == "prompt_generation":
            self.summary["generation_calls"] += 1
            self.summary["generation_input_tokens"] += input_tokens
            self.summary["generation_output_tokens"] += output_tokens
            self.summary["generation_total_tokens"] += input_tokens + output_tokens
            bucket["generation_calls"] += 1
            bucket["generation_input_tokens"] += input_tokens
            bucket["generation_output_tokens"] += output_tokens
            bucket["generation_total_tokens"] += input_tokens + output_tokens
            if phase == "initialization":
                self.summary["initial_candidates_generated"] += 1
            if phase == "warmup":
                self.summary["warmup_calls"] += 1
        elif call_type == "task_evaluation":
            self.summary["evaluation_inference_calls"] += 1
            self.summary["evaluation_input_tokens"] += input_tokens
            self.summary["evaluation_output_tokens"] += output_tokens
            self.summary["evaluation_total_tokens"] += input_tokens + output_tokens
            bucket["evaluation_inference_calls"] += 1
            bucket["evaluation_input_tokens"] += input_tokens
            bucket["evaluation_output_tokens"] += output_tokens
            bucket["evaluation_total_tokens"] += input_tokens + output_tokens

    def record_evaluation_request(self, num_examples):
        phase = _CONTEXT["phase"]
        bucket = self._phase_bucket(phase)
        num_examples = int(num_examples or 0)
        self.summary["evaluation_requests"] += 1
        self.summary["evaluation_requested_examples"] += num_examples
        bucket["evaluation_requests"] += 1
        bucket["evaluation_requested_examples"] += num_examples
        if phase == "initialization":
            self.summary["initial_candidates_evaluated"] += 1

    def record_cache_hit(self, count=1):
        count = int(count or 0)
        self.summary["evaluation_cache_hits"] += count
        self._phase_bucket()["cache_hits"] += count

    def record_cache_miss(self, count=1):
        count = int(count or 0)
        self.summary["evaluation_cache_misses"] += count
        self._phase_bucket()["cache_misses"] += count

    def record_initial_pool(self, loaded=None, selected=None):
        if loaded is not None:
            self.summary["initial_candidates_loaded"] = int(loaded)
        if selected is not None:
            self.summary["initial_candidates_selected"] = int(selected)

    def record_initial_selection(self, elapsed, selected=None):
        self.summary["initial_selection_time"] += float(elapsed or 0.0)
        if selected is not None:
            self.summary["initial_candidates_selected"] = int(selected)

    def record_model_loading(self, elapsed):
        elapsed = float(elapsed or 0.0)
        self.model_loading_time += elapsed
        self.summary["model_loading_time"] += elapsed

    def finish(self):
        for phase in list(self._phase_starts):
            self.end_phase(phase)
        self.total_runtime = time.perf_counter() - self._start
        self.summary["total_runtime"] = self.total_runtime
        self.finished_at = datetime.now().isoformat(timespec="seconds")

    def to_dict(self):
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "method": self.args.get("evo_mode"),
            "task": self.args.get("task"),
            "dataset": self.args.get("dataset"),
            "seed": self.args.get("seed"),
            "args": self.args,
            "summary": self.summary,
            "phase_times": self.phase_times,
            "phase_stats": self.phase_stats,
        }

    def save(self, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        data = self.to_dict()
        json_path = os.path.join(output_dir, "compute_budget.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        row = {
            "method": data["method"],
            "task": data["task"],
            "dataset": data["dataset"],
            "seed": data["seed"],
        }
        row.update(self.summary)
        csv_path = os.path.join(output_dir, "compute_budget.csv")
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)

        phase_rows = []
        for phase, phase_stats in self.phase_stats.items():
            phase_row = {
                "method": data["method"],
                "task": data["task"],
                "dataset": data["dataset"],
                "seed": data["seed"],
                "phase": phase,
                "phase_time": self.phase_times.get(phase, 0.0),
            }
            phase_row.update(phase_stats)
            phase_rows.append(phase_row)

        phase_csv_path = os.path.join(output_dir, "compute_budget_by_phase.csv")
        if phase_rows:
            with open(phase_csv_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(phase_rows[0].keys()))
                writer.writeheader()
                writer.writerows(phase_rows)


def record_llm_call(input_tokens, output_tokens, elapsed):
    if _ACTIVE_STATS is not None:
        _ACTIVE_STATS.record_llm_call(input_tokens, output_tokens, elapsed)


def record_evaluation_request(num_examples):
    if _ACTIVE_STATS is not None:
        _ACTIVE_STATS.record_evaluation_request(num_examples)


def record_cache_hit(count=1):
    if _ACTIVE_STATS is not None:
        _ACTIVE_STATS.record_cache_hit(count)


def record_cache_miss(count=1):
    if _ACTIVE_STATS is not None:
        _ACTIVE_STATS.record_cache_miss(count)
