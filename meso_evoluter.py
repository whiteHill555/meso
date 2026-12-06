"""MESO prompt optimizer.

This module contains the publishable implementation of the mutation-enhanced
Snake Optimizer used in the manuscript.  Continuous two-dimensional
coordinates select two prompts from the current population; an LLM fuses the
selected prompts, and the candidate is accepted greedily on the development
set.  After the base population update, elite-centroid-guided mutation is
applied in the same position-index space.
"""

import json
import os
import random
import time

import numpy as np

from compute_stats import (
    get_active_stats,
    record_cache_hit,
    set_call_context,
    stats_context,
)
from infer import evaluate_optimized_prompt
from llm_client import llm_query, paraphrase
from utils import get_final_prompt, k_init_pop, load_cls_data, read_lines


class MESOEvoluter:
    """Mutation-enhanced prompt optimizer with elite-centroid guidance."""

    def __init__(self, args, evaluator):
        self.args = args
        self.evaluator = evaluator
        self.logger = evaluator.logger
        self.public_out_path = evaluator.public_out_path
        self.client = evaluator.client
        self.llm_config = dict(evaluator.llm_config or {})
        if getattr(args, "local_model_path", None):
            self.llm_config["local_model_path"] = args.local_model_path

        self.population = []
        self.population_positions = None
        self.population_fitness = []
        self.prompts2mark = {}
        self.evaluated_prompts = {}
        self.optimization_candidate_budget = int(
            getattr(args, "optimization_candidate_budget", 0) or 0
        )
        if self.optimization_candidate_budget < 0:
            raise ValueError("optimization_candidate_budget must be non-negative")
        self.optimization_candidate_count = 0
        self.optimization_budget_exhausted = False
        self.optimization_budget_trace = []
        self.optimization_best_score = -float("inf")
        self._budget_exhaustion_logged = False

        self.elite_frac = float(args.meso_elite_frac)
        self.elite_rounding = args.meso_elite_rounding
        self.alpha = float(args.meso_alpha)
        self.beta = float(args.meso_beta)
        self.mutation_probability = float(args.meso_prob)
        self.mutation_scope = args.meso_scope
        self.min_improvement = float(args.meso_min_improvement)
        self._validate_meso_parameters()

        if args.task == "sim":
            self.eval_src = evaluator.dev_src[: args.sample_num]
            self.eval_tgt = [item[: args.sample_num] for item in evaluator.dev_tgt]
        else:
            src, tgt = load_cls_data(evaluator.verbalizers, args.dev_file)
            if args.sample_num < len(src):
                state = random.getstate()
                random.seed(args.seed)
                indices = sorted(random.sample(range(len(src)), args.sample_num))
                random.setstate(state)
                self.eval_src = [src[i] for i in indices]
                self.eval_tgt = [tgt[i] for i in indices]
            else:
                self.eval_src, self.eval_tgt = src, tgt

        self.logger.info("===== MESO elite-centroid optimizer initialized =====")
        self.logger.info(
            "elite_frac=%.4f, rounding=%s, alpha=%.4f, beta=%.4f, p=%.4f",
            self.elite_frac,
            self.elite_rounding,
            self.alpha,
            self.beta,
            self.mutation_probability,
        )

    def _validate_meso_parameters(self):
        if not 0.0 < self.elite_frac <= 1.0:
            raise ValueError("meso_elite_frac must be in (0, 1]")
        if self.alpha < 0.0 or self.beta < 0.0:
            raise ValueError("meso_alpha and meso_beta must be non-negative")
        if not 0.0 <= self.mutation_probability <= 1.0:
            raise ValueError("meso_prob must be in [0, 1]")
        if self.min_improvement < 0.0:
            raise ValueError("meso_min_improvement must be non-negative")

    def _try_consume_candidate(self, stage):
        limit = self.optimization_candidate_budget
        if limit <= 0:
            return True
        if self.optimization_candidate_count >= limit:
            self.optimization_budget_exhausted = True
            if not self._budget_exhaustion_logged:
                self.logger.info(
                    "Optimization candidate budget exhausted: %d/%d",
                    self.optimization_candidate_count,
                    limit,
                )
                self._budget_exhaustion_logged = True
            return False
        self.optimization_candidate_count += 1
        return True

    def _record_candidate(self, stage, score):
        score = float(score)
        self.optimization_best_score = max(self.optimization_best_score, score)
        self.optimization_budget_trace.append(
            {
                "candidate_index": self.optimization_candidate_count,
                "stage": stage,
                "candidate_score": score,
                "best_score_so_far": self.optimization_best_score,
            }
        )

    def _write_budget_trace(self):
        if not self.optimization_candidate_budget and not self.optimization_budget_trace:
            return
        payload = {
            "method": "meso",
            "dataset": self.args.dataset,
            "seed": self.args.seed,
            "candidate_budget": self.optimization_candidate_budget,
            "candidate_count": self.optimization_candidate_count,
            "budget_exhausted": self.optimization_budget_exhausted,
            "trace": self.optimization_budget_trace,
        }
        with open(
            os.path.join(self.public_out_path, "optimization_budget_trace.json"),
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)

    def _load_initial_population(self):
        args = self.args
        dataset = args.dataset
        stats = get_active_stats()
        if stats is not None:
            stats.start_phase("initialization")
            set_call_context(phase="initialization", call_type="unclassified")

        manual_path = f"./data/{args.task}/{dataset}/prompts.txt"
        automatic_path = f"./data/{args.task}/{dataset}/prompts_auto.txt"
        manual_prompts = read_lines(manual_path)
        automatic_prompts = read_lines(automatic_path) if os.path.exists(automatic_path) else []
        self.prompts2mark = {p: "manual" for p in manual_prompts}
        self.prompts2mark.update({p: "automatic" for p in automatic_prompts})

        cache_path = args.cache_path or (
            f"./data/{args.task}/{dataset}/seed{args.seed}/prompts.json"
        )
        cache_loaded = False
        self.evaluated_prompts = {}
        try:
            with open(cache_path, "r", encoding="utf-8") as handle:
                self.evaluated_prompts = json.load(handle)
            cache_loaded = True
            self.logger.info("Loaded initial candidate scores from %s", cache_path)
            initial_pool = sorted(
                self.evaluated_prompts,
                key=lambda prompt: float(self.evaluated_prompts[prompt][-1]),
                reverse=True,
            )
        except (FileNotFoundError, json.JSONDecodeError):
            initial_pool = manual_prompts + automatic_prompts
            self.logger.info("Evaluating initial candidate pool (%d prompts)", len(initial_pool))
            for prompt in initial_pool:
                result = self.evaluator.forward(prompt, self.eval_src, self.eval_tgt)
                self.evaluated_prompts[prompt] = result["scores"]
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            with open(cache_path, "w", encoding="utf-8") as handle:
                json.dump(self.evaluated_prompts, handle, ensure_ascii=False, indent=2)

        if not initial_pool:
            raise ValueError("No initial prompts were found for the selected task and dataset")

        initial_pool = sorted(
            initial_pool,
            key=lambda prompt: float(self.evaluated_prompts[prompt][-1]),
            reverse=True,
        )

        population = k_init_pop(
            args.initial_mode,
            initial_pool,
            k=args.popsize,
        )
        if len(population) < args.popsize:
            raise ValueError(
                f"Initial prompt pool has only {len(population)} usable prompts; "
                f"popsize={args.popsize}"
            )
        self.population = list(population[: args.popsize])

        client = self.evaluator.client
        with stats_context(phase="warmup", call_type="prompt_generation"):
            paraphrase(
                sentence="Hi, I am a student.",
                type=args.llm_type,
                client=client,
                temperature=0.5,
                **self.llm_config,
            )

        self.population_positions = np.random.rand(args.popsize, 2)
        self.population_fitness = [self._score(prompt) for prompt in self.population]
        self._write_population("step0_pop_para.txt")

        if stats is not None:
            if cache_loaded:
                record_cache_hit(len(self.population))
            stats.record_initial_selection(0.0, selected=len(self.population))
            stats.end_phase("initialization")
            stats.start_phase("optimization")
            set_call_context(phase="optimization", call_type="unclassified")

    def _score(self, prompt):
        values = self.evaluated_prompts.get(prompt, [0.0])
        return float(values[-1])

    def _write_population(self, filename):
        with open(os.path.join(self.public_out_path, filename), "w", encoding="utf-8") as handle:
            for prompt in self.population:
                scores = self.evaluated_prompts.get(prompt, [0.0])
                score_text = "\t".join(str(round(float(value), 6)) for value in scores)
                handle.write(
                    f"{self.prompts2mark.get(prompt, 'meso')}\t{prompt}\t{score_text}\n"
                )

    def _generate_prompt(self, position, population=None):
        source = self.population if population is None else population
        if not source:
            return ""
        values = np.nan_to_num(np.asarray(position, dtype=float), nan=0.5)
        values = np.clip(values, 0.0, 1.0)
        size = len(source)
        first = source[int(values[0] * size) % size]
        second = source[int(values[1] * size) % size]
        instruction = (
            "Please combine the advantages of the following two prompts to generate "
            "a new and better prompt:\n\n"
            f"Prompt 1: {first}\n"
            f"Prompt 2: {second}\n\n"
            "Requirements:\n"
            "1. Keep the advantages of both prompts\n"
            "2. Generate a new, clearer prompt\n"
            "3. Only output the new prompt itself, no other content"
        )
        result = llm_query(
            self.client,
            instruction,
            type=self.args.llm_type,
            task=False,
            temperature=0.5,
            **self.llm_config,
        )
        return get_final_prompt(result).strip()

    def _evaluate_candidate(self, position, stage, old_score, population=None):
        if not self._try_consume_candidate(stage):
            return None, old_score, False
        prompt = self._generate_prompt(position, population=population)
        if not prompt:
            return None, old_score, False
        if prompt not in self.evaluated_prompts:
            result = self.evaluator.forward(prompt, self.eval_src, self.eval_tgt)
            self.evaluated_prompts[prompt] = result["scores"]
        score = self._score(prompt)
        self._record_candidate(stage, score)
        return prompt, score, True

    @staticmethod
    def _clip(position):
        return np.nan_to_num(np.clip(position, 0.0, 1.0), nan=0.5)

    def _snake_trial(self, index, positions, scores, food, step, total, male_count):
        dim = positions.shape[1]
        temperature = np.exp(-(step + 1) / total)
        quantity = min(0.5 * np.exp(((step + 1) - total) / total), 1.0)
        flag = 1 if np.random.randint(0, 2) == 0 else -1

        if quantity < 0.25:
            if index < male_count:
                group = positions[:male_count]
                group_scores = scores[:male_count]
            else:
                group = positions[male_count:]
                group_scores = scores[male_count:]
            local = np.random.randint(len(group))
            attenuation = np.exp(-group_scores[local] / (scores[index] + 1e-10))
            return self._clip(group[local] + flag * 0.05 * attenuation * np.random.rand(dim))

        if temperature > 0.6:
            return self._clip(food + 2.0 * flag * temperature * np.random.rand(dim) * (food - positions[index]))

        female_best = np.argmax(scores[male_count:]) + male_count
        male_best = np.argmax(scores[:male_count])
        if np.random.rand() > 0.5:
            if index < male_count:
                factor = np.exp(-scores[female_best] / (scores[index] + 1e-10))
                target = quantity * positions[female_best]
            else:
                factor = np.exp(-scores[male_best] / (scores[index] + 1e-10))
                target = quantity * positions[male_best]
            return self._clip(positions[index] + 2.0 * factor * np.random.rand(dim) * (target - positions[index]))

        if index < male_count:
            partner = positions[index + male_count]
            factor = np.exp(-scores[index + male_count] / (scores[index] + 1e-10))
        else:
            partner = positions[index - male_count]
            factor = np.exp(-scores[index - male_count] / (scores[index] + 1e-10))
        return self._clip(positions[index] + 2.0 * np.random.rand(dim) * factor * (quantity * partner - positions[index]))

    def _apply_egg_laying(self, population, positions, scores):
        if len(population) != self.args.popsize:
            return
        male_count = self.args.popsize // 2
        targets = [int(np.argmin(scores[:male_count]))]
        targets.append(male_count + int(np.argmin(scores[male_count:])))
        for target in targets:
            if not self._try_consume_candidate("egg_laying"):
                return
            egg_position = np.random.rand(2)
            prompt = self._generate_prompt(egg_position, population=population)
            if not prompt:
                continue
            if prompt not in self.evaluated_prompts:
                result = self.evaluator.forward(prompt, self.eval_src, self.eval_tgt)
                self.evaluated_prompts[prompt] = result["scores"]
            score = self._score(prompt)
            self._record_candidate("egg_laying", score)
            if score > scores[target]:
                population[target] = prompt
                positions[target] = egg_position
                scores[target] = score
                self.prompts2mark[prompt] = "meso"

    def _elite_count(self, size):
        raw = self.elite_frac * size
        if self.elite_rounding == "ceil":
            count = int(np.ceil(raw))
        elif self.elite_rounding == "floor":
            count = int(np.floor(raw))
        else:
            count = int(np.floor(raw + 0.5))
        return max(1, min(size, count))

    def _apply_elite_mutation(self, population, positions, scores, step):
        elite_count = self._elite_count(len(population))
        elite_indices = np.argsort(scores)[-elite_count:]
        centroid = positions[elite_indices].mean(axis=0)
        for index in range(len(population)):
            if self.mutation_scope == "non_elite" and index in elite_indices:
                continue
            if np.random.rand() >= self.mutation_probability:
                continue
            candidate_position = self._clip(
                positions[index]
                + self.alpha * (centroid - positions[index])
                + self.beta * np.random.randn(positions.shape[1])
            )
            prompt, score, generated = self._evaluate_candidate(
                candidate_position,
                "meso_mutation",
                scores[index],
                population=population,
            )
            if generated and prompt and score > scores[index] + self.min_improvement:
                population[index] = prompt
                positions[index] = candidate_position
                scores[index] = score
                self.prompts2mark[prompt] = "meso"
        self.logger.info(
            "MESO step %d: elite_count=%d/%d, elite_indices=%s, centroid=%s",
            step + 1,
            elite_count,
            len(population),
            elite_indices.tolist(),
            np.round(centroid, 4).tolist(),
        )

    def _best(self):
        index = int(np.argmax(self.population_fitness))
        return self.population[index], float(self.population_fitness[index])

    def _write_budgeted_test(self):
        order = np.argsort(self.population_fitness)[::-1]
        self.population = [self.population[i] for i in order]
        self.population_positions = self.population_positions[order]
        self.population_fitness = [self.population_fitness[i] for i in order]
        marks = [self.prompts2mark.get(prompt, "meso") for prompt in self.population]
        evaluate_optimized_prompt(
            self.population[:3],
            marks[:3],
            os.path.join(self.public_out_path, f"step{self.args.budget - 1}_pop_test.txt"),
            self.evaluator,
            self.args,
        )

    def evolute(self):
        self._load_initial_population()
        pop_size = self.args.popsize
        total = self.args.budget
        male_count = pop_size // 2
        positions = np.asarray(self.population_positions, dtype=float)
        scores = np.asarray(self.population_fitness, dtype=float)
        best_prompt, best_score = self._best()
        self.optimization_best_score = best_score
        if self.optimization_candidate_budget > 0:
            self.optimization_budget_trace.append(
                {
                    "candidate_index": 0,
                    "stage": "initial_population",
                    "candidate_score": best_score,
                    "best_score_so_far": best_score,
                }
            )

        for step in range(total):
            food_index = int(np.argmax(scores))
            food = positions[food_index].copy()
            old_population = list(self.population)
            old_positions = positions.copy()
            old_scores = scores.copy()
            next_population = list(old_population)
            next_positions = old_positions.copy()
            next_scores = old_scores.copy()

            for index in range(pop_size):
                trial_position = self._snake_trial(
                    index,
                    old_positions,
                    old_scores,
                    food,
                    step,
                    total,
                    male_count,
                )
                prompt, score, generated = self._evaluate_candidate(
                    trial_position,
                    "base_update",
                    old_scores[index],
                    population=old_population,
                )
                if generated and prompt and score > old_scores[index]:
                    next_population[index] = prompt
                    next_positions[index] = trial_position
                    next_scores[index] = score
                    self.prompts2mark[prompt] = "meso"

            if np.random.rand() < 0.5:
                self._apply_egg_laying(next_population, next_positions, next_scores)

            self.population = next_population
            positions = next_positions
            scores = next_scores
            self.population_positions = positions
            self.population_fitness = scores.tolist()

            self._apply_elite_mutation(self.population, positions, scores, step)
            self.population_positions = positions
            self.population_fitness = scores.tolist()
            best_prompt, best_score = self._best()
            self.optimization_best_score = max(self.optimization_best_score, best_score)
            self.logger.info("MESO step %d/%d best: %.6f", step + 1, total, best_score)
            self._write_population(f"step{step + 1}_pop.txt")

        self._write_budgeted_test()
        self._write_budget_trace()
        stats = get_active_stats()
        if stats is not None:
            stats.end_phase("optimization")
        return best_prompt, best_score
