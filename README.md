# MESO Prompt Optimization

This directory provides the MESO (elite-centroid-guided mutation) implementation for prompt optimization. The code includes MESO and the data loading, model inference, metric computation, and computational-cost accounting modules required to run it.

## 1. Environment and Model

Run the commands from the project root directory.

The implementation uses a locally deployed Hugging Face Transformers model. A compatible Python environment with PyTorch, Transformers, NumPy, tqdm, and the ASSET/SARI evaluation dependencies is required. Specify the model path through `--local_model_path`, for example:

```text
D:\models\qwen2.5-7b-instruct
```

By default, prompt generation uses temperature=0.5, top_p=0.95, sampling-based decoding, and a maximum of 128 newly generated tokens. Task evaluation follows the settings implemented in the inference module.

## 2. Initial Prompts and Data Locations

MESO obtains its initial prompt candidates from two files in each dataset directory:

```text
data/cls/<dataset>/prompts.txt       # Manually designed initial prompts
data/cls/<dataset>/prompts_auto.txt  # Automatically generated initial candidates
```

The classification datasets include `cr`, `mr`, `sst2`, `agnews`, `trec`, and `nt`. Their data partitions are stored in:

```text
data/cls/<dataset>/seed5/
data/cls/<dataset>/seed10/
data/cls/<dataset>/seed15/
```

Each seed directory contains development and test files. Because file names differ slightly across datasets, explicitly specify `--dev_file` and `--test_file` when running an experiment. For example, the Nuclear_Tweets files are:

```text
data/cls/nt/seed5/dev.txt
data/cls/nt/seed5/test.txt
```

The ASSET text simplification data are located at:

```text
data/sim/asset/dev/
data/sim/asset/test/
data/sim/asset/prompts.txt
data/sim/asset/prompts_auto.txt
```

## 3. Running Example

The following command runs MESO on TREC with seed 5, using 200 development examples, 500 test examples, a population size of 10, and five optimization iterations:

```powershell
python run.py `
  --task cls `
  --dataset trec `
  --dev_file ".\data\cls\trec\seed5\dev.txt" `
  --test_file ".\data\cls\trec\seed5\test.txt" `
  --batch-size 128 `
  --seed 5 `
  --sample_num 200 `
  --test_sample_num 500 `
  --budget 5 `
  --popsize 10 `
  --evo_mode meso `
  --llm_type local `
  --local_model_path "D:\models\qwen2.5-7b-instruct" `
  --position pre `
  --max-new-tokens 128 `
  --meso_elite_frac 0.3 `
  --meso_elite_rounding ceil `
  --meso_alpha 0.5 `
  --meso_beta 0.1 `
  --meso_prob 0.3 `
  --cache_path ".\data\cls\trec\seed5\prompts.json" `
  --output "..\outputs\meso\qwen\cls\trec\seed5"
```

When changing the dataset or random seed, update `--dataset`, the data file paths, `--seed`, `--cache_path`, and `--output`. The `--cache_path` argument specifies the prompt-score cache. If `prompts.json` already exists at that location, it is loaded first so that the same initial candidates do not need to be evaluated again.

## 4. Results and Optimized Prompts

After execution, the directory specified by `--output` contains the MESO logs and evaluation results. For example, the output directory for the TREC experiment is organized as follows:

```text
outputs/meso/qwen/cls/trec/seed5/
├── evol.log
├── compute_budget.json
├── compute_budget.csv
├── compute_budget_by_phase.csv
├── step0_pop_para.txt
├── step0_pop.txt
├── ...
└── step4_pop_test.txt
```

The files are described below:

- `step0_pop_para.txt`: the initial prompt population selected from the candidate pool.
- `stepN_pop.txt`: the prompt population after optimization step `N`. The final population is ranked by development-set performance.
- `step4_pop_test.txt`: the final evaluation of the selected candidates on the test set. In the `----------sorted results----------` section, entries are sorted by test-set performance; the first entry is the best prompt reported for the run.
- `evol.log`: the execution log, including MESO parameters, elite selection, mutation, and candidate acceptance.
- `compute_budget.json`, `compute_budget.csv`, and `compute_budget_by_phase.csv`: the numbers of generation and evaluation calls, token consumption, and runtime.

The optimized prompts released with this project are organized by task, dataset, and random seed:

```text
results/
├── cls/
│   ├── agnews/best_prompts.txt
│   ├── cr/best_prompts.txt
│   ├── mr/best_prompts.txt
│   ├── sst2/best_prompts.txt
│   ├── trec/best_prompts.txt
│   └── nt/best_prompts.txt
└── sim/
    └── asset/best_prompts.txt
```

Each `best_prompts.txt` contains the highest-scoring prompt selected by MESO for the corresponding dataset under the three random seeds.
