# Dynamics of Self-Play Data

### Setup

To get access to a GPU node:
```bash
salloc -p kempner_h200 --account=kempner_murthy_users --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=32G --gres=gpu:1 -t 00-01:00:00
```

### Verifying Seed Tasks (Countdown, Sokoban)

Here we define seed tasks as tasks that are generated procedurally without an LLM.

### Running SGS Simple for the Tasks (Countdown, Sokoban)


### Running SGS vs. GRPO 150-Step Sweep (Countdown, Sokoban)


### Paths to SGS Synthetic Tasks ```synthetic.jsonl```

#### Countdown

- `/n/netscratch/dam_lab/Lab/exu/sgs/runs/sgs-onpolicy-grpo-prefilter-qwen3-4b-countdown-L1-10-150steps-mbs32-k8-resp4096-optim-reset-20261223-142454-j4681564_1/synthetic.jsonl`
- `/n/netscratch/dam_lab/Lab/exu/sgs/runs/sgs-onpolicy-grpo-prefilter-qwen3-4b-countdown-L1-3-10-150steps-mbs32-k8-resp4096-optim-reset-20261223-150903-j4681564_2/synthetic.jsonl`
- `/n/netscratch/dam_lab/Lab/exu/sgs/runs/sgs-onpolicy-grpo-prefilter-qwen3-4b-countdown-L1-3-5-10-150steps-mbs32-k8-resp4096-optim-reset-20261223-220308-j4681564_3/synthetic.jsonl`
- `/n/netscratch/dam_lab/Lab/exu/sgs/runs/sgs-onpolicy-grpo-prefilter-qwen3-4b-countdown-L1-3-5-7-10-150steps-mbs32-k8-resp4096-optim-reset-20261224-013646-j4681564_4/synthetic.jsonl`
- `/n/netscratch/dam_lab/Lab/exu/sgs/runs/sgs-onpolicy-grpo-prefilter-qwen3-4b-countdown-L10-150steps-mbs32-k8-resp4096-optim-reset-20261223-135550-j4681564_0/synthetic.jsonl`

#### Sokoban

- `/n/netscratch/dam_lab/Lab/exu/sgs/runs/sgs-onpolicy-grpo-prefilter-qwen3-4b-sokoban-L1-2-4-6-7-150steps-mbs32-k8-resp4096-optim-reset-20261224-111001-j4681607_4/synthetic.jsonl`
- `/n/netscratch/dam_lab/Lab/exu/sgs/runs/sgs-onpolicy-grpo-prefilter-qwen3-4b-sokoban-L1-2-4-7-150steps-mbs32-k8-resp4096-optim-reset-20261224-091350-j4681607_3/synthetic.jsonl`
- `/n/netscratch/dam_lab/Lab/exu/sgs/runs/sgs-onpolicy-grpo-prefilter-qwen3-4b-sokoban-L1-2-7-150steps-mbs32-k8-resp4096-optim-reset-20261224-055111-j4681607_2/synthetic.jsonl`
- `/n/netscratch/dam_lab/Lab/exu/sgs/runs/sgs-onpolicy-grpo-prefilter-qwen3-4b-sokoban-L1-7-150steps-mbs32-k8-resp4096-optim-reset-20261224-053912-j4681607_1/synthetic.jsonl`
- `/n/netscratch/dam_lab/Lab/exu/sgs/runs/sgs-onpolicy-grpo-prefilter-qwen3-4b-sokoban-L7-150steps-mbs32-k8-resp4096-optim-reset-20261224-041659-j4681607_0/synthetic.jsonl`

### Verifying the SGS Synthetic Tasks from ```synthetic.jsonl``` (Countdown, Sokoban)

From the repo root, select one SGS run per task and verify its `synthetic.jsonl`. These
checks report whether each generated problem is solvable (they do not check the stored
generation solution).

```bash
source env.sh

"$PYTHON" -m misc.verify_countdown_sgs_data COUNTDOWN_SYNTHETIC_PATH

"$PYTHON" -m misc.verify_sokoban_sgs_data SOKOBAN_SYNTHETIC_PATH
```


### How does the proportion of solvable tasks evolve across iterations of Simple SGS for Countdown tasks?
1. Create a very difficult training & validation dataset of Countdown tasks. Evaluate how the base model performs on this task, and how GRPO training does on this task. Find a difficulty setting where the base model and the GRPO-trained models perform poorly.

To create the difficult validation set of countdown tasks:
```bash
source env.sh
"$PYTHON" -m misc.gen_countdown_data \
  --levels 15 \
  --n 1000 \
  --seed 0 \
  --out data/countdown/countdown_val_100_L15.jsonl
```

...And evaluate the base model on the validation set of countdown tasks:
```bash
salloc -p kempner_h200 --account=kempner_murthy_users --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=32G --gres=gpu:1 -t 00-01:00:00
source env.sh
"$PYTHON" -m sgs.eval \
  --task countdown \
  --checkpoints Qwen/Qwen3-4B \
  --datasets val=data/countdown/countdown_val_100_L15.jsonl \
  --n 8 \
  --out-dir /n/holylabs/LABS/dam_lab/Users/exu/self-improving/files/results/base_model_countdown_eval_L15_pass8
```

The base model performed poorly on this task, so let's use this difficulty to compare GRPO and SGS. Create the training set.
```bash
source env.sh
"$PYTHON" -m misc.gen_countdown_data \
  --levels 15 \
  --n 1000 \
  --seed 1000 \
  --out data/countdown/countdown_10_L15.jsonl
```

...Then train a model using GRPO to see how it does on this difficult task:
```bash
sbatch -A kempner_dam_lab -p kempner_h200 --array=0 \
  --export=ALL,TASK_NAME=countdown,STEPS=300,EVAL_EVERY=10,TRAIN_SEED=0,CONFIG_LABEL=L15,TRAIN_DATASET=data/countdown/countdown_1000_L15.jsonl,VAL_DATASET=data/countdown/countdown_val_1000_L15.jsonl \
  slurm_scripts/train/grpo_steps.sbatch
```

REPEAT: Continue increasing the difficulty level until both base models and GRPO-trained models perform poorly.


2. Create three sets of validation datasets of Countdown tasks. One that is easy, one that is difficult, and one that contains a spectrum of difficulties. We already created one that was difficult in Step 1.

To create the easy validation set, use the following command:
```bash
source env.sh
"$PYTHON" -m misc.gen_countdown_data \
  --levels 3 \
  --n 1000 \
  --seed 1 \
  --out data/countdown/countdown_val_1000_L3.jsonl
```

To create the spectrum of difficulties, run:
```bash
"$PYTHON" -m misc.gen_countdown_data \
  --levels 3,5,10,15 \
  --n 1000 \
  --seed 1 \
  --out data/countdown/countdown_val_1000_L3-5-10-15.jsonl
```


3. Use GRPO and SGS Simple to compare how the performance of these training techniques. Here, performance refers to the performance on the difficult validation set. Extend the number of optimizer steps from 150 to 300 then 600 if you see model improvement. Investigate settings where GRPO remains poor but SGS Simple succeeds.

Run the comparison with GRPO:
```bash
sbatch -A kempner_dam_lab -p kempner_h200 --array=0 \
  --export=ALL,TASK_NAME=countdown,STEPS=150,EVAL_EVERY=10,TRAIN_SEED=0,CONFIG_LABEL=L15,TRAIN_DATASET=data/countdown/countdown_1000_L15.jsonl,VAL_DATASET=data/countdown/countdown_val_1000_L15.jsonl \
  slurm_scripts/train/grpo_steps.sbatch
```
...and SGS-Simple:
```bash
sbatch -A kempner_dam_lab -p kempner_h200 \
  --export=ALL,STEPS=150,EVAL_EVERY=10,TRAIN_SEED=0,TRAIN_DATASET=data/countdown/countdown_10_L15.jsonl,VAL_DATASET=data/countdown/countdown_val_1000_L15.jsonl \
  slurm_scripts/train/sgs_simple_steps.sbatch
```

4. Once you identify an appropriate number of optimizer steps, save the GRPO and SGS Simple runs. Plot validation pass@k against optimizer steps. The plot is saved automatically under `files/results/grpo_vs_sgs_simple_countdown/` (or `files/results/grpo_vs_sgs_simple_sokoban/` for Sokoban); use `--metric` to choose pass@1, pass@5, or pass@8 (default: pass@8).

```bash
python -m visualize.grpo_vs_sgs_simple_val_vs_steps \
  --grpo-run /n/netscratch/dam_lab/Lab/exu/sgs/runs/grpo-qwen3-4b-countdown-L15-150steps-bs32-mbs32-k8-resp4096-20270102-014930-j7300115_0 \
  --sgs-run /n/netscratch/dam_lab/Lab/exu/sgs/runs/sgs-simple-qwen3-4b-countdown-L15-150steps-mbs256-k8-resp4096-20270102-025343-j7300162 \
  --output files/results/grpo_vs_sgs_simple_countdown/pass8_vs_steps.png
```

5. Take the synthetic dataset generated by SGS Simple during the optimization process.

For the 150-step run:
```
/n/netscratch/dam_lab/Lab/exu/sgs/runs/sgs-simple-qwen3-4b-countdown-L15-150steps-mbs256-k8-resp4096-20270102-025343-j7300162/synthetic.jsonl
```

For the 300-step run:
```
/n/netscratch/dam_lab/Lab/exu/sgs/runs/sgs-simple-qwen3-4b-countdown-L15-300steps-mbs256-k8-resp4096-20270101-204831-j7239574/synthetic.jsonl
```

6. Record what proportion of tasks are solvable (according to our brute-force verifier) at each iteration of SGS Simple.

```bash
python visualize/sgs_simple_countdown_solvability.py /path/to/synthetic.jsonl \
  --output files/results/countdown_solvability.png
```

### How does the proportion of solvable tasks evolve across iterations of Simple SGS for Sokoban tasks?
1. Create a very difficult training & validation dataset of Sokoban tasks. Evaluate how the base model performs on this task, and how GRPO training does on this task. Find a difficulty setting where the base model and the GRPO-trained models perform poorly.

To generate a difficult validation set of Sokoban tasks:
```bash
source env.sh
"$PYTHON" -m misc.gen_sokoban_data \
  --levels 7 \
  --n 100 \
  --seed 1 \
  --out data/sokoban/sokoban_val_100_L7.jsonl
```

Get a GPU node:
```bash
salloc -p kempner_h200 --account=kempner_murthy_users --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=32G --gres=gpu:1 -t 00-01:00:00
```

...And evaluate the base model on the validation set of Sokoban tasks:
```bash
source env.sh
"$PYTHON" -m sgs.eval \
  --task countdown \
  --checkpoints Qwen/Qwen3-4B \
  --datasets val=data/countdown/countdown_val_1000_L10.jsonl \
  --out-dir /n/holylabs/LABS/dam_lab/Users/exu/self-improving/files/results/base_model_countdown_eval
```

REPEAT: Continue increasing the difficulty level until both base models and GRPO-trained models perform poorly.


2. Create two tiers of validation datasets of Countdown tasks. One that is easy, and one that is difficult.



3. Use GRPO and SGS Simple to compare how the performance of these training techniques. Here, performance refers to the performance on the difficult validation set. Extend the number of optimizer steps to 300 then 600 if you see model improvement. Aim for around 75% to 80% validation performance. 
4. Once you identify a number of optimizer steps that is appropriate, run GRPO and SGS Simple again.



5. Take the synthetic dataset generated by SGS Simple during the optimization process.
6. Record what proportion of tasks are solvable (according to our brute-force verifier) at each iteration of SGS Simple.




### How does the proportion of unique tasks evolve across iterations of SGS with On-Policy GRPO?


### How does the proportion of correct question-answer generations evolve across iterations of SGS with On-Policy GRPO?




### Is self-play data generated by one model family more or less useful to train a model from a different family? For example, does Qwen or Llama train better on data generated through Qwen3-8B self-play?


### How quickly does self-play data lose its utility? Is it possible to only train on the first set of examples generated through self-play?


### How useful are malformed or impossible-to-solve self-play synthetic tasks for learning? Can models still learn from them? Train models on different impossible-possible data mixtures and see how they shape learning.


### Does the data produced by self-play produce a reliable curriculum, or can you shuffle the self-play data to achieve the same result?
 


