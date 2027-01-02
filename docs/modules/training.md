# Training

Status: approved 2026-12-27

## Setup
Own PyTorch loop: mixed precision, AdamW, warmup then decay, label smoothing 0.1, batches
sized by token count with gradient accumulation. Batch size is tuned locally and not committed.
Checkpoints are resumable. Seeds and data versions are recorded per run.

## Stages
1. **Tiny run.** Tiny model on 500,000 pairs, through export and inference. Proves the pipeline.
2. **Base.** Full model on the web corpus until validation chrF stops improving.
3. **Dialogue and styles.** Continue on a mix of web and synthetic data, raising the synthetic
   share. Keep enough web data to avoid losing general ability.
4. **Optional distillation.** If targets prove noisy, have the teacher re-translate part of the
   web English and train on that.

## Backup
`.\envi backup` zips into `backup/` what git does not hold and would be lost or costly to remake:
synthetic data, tokenizer, web domain lists, baseline outputs, and the base and style models.
Unpack at the repository root to restore. `--full` adds the checkpoints needed to resume a run,
`--with-secrets` the local notes. Web files and datasets come back with `.\envi prepare`.

## Running
Install with `uv sync --extra train --group data` (add `--group teacher` for the local teacher).
A plain `uv sync` installs the translation runtime only and removes PyTorch again.

`.\envi train NAME --size tiny --pairs 500000 --epochs 8` writes `runs/<tier>/NAME/` (`run.json`,
`log.jsonl`, `checkpoint.pt`). `.\envi train NAME` then continues from the last checkpoint with the
settings saved in `run.json`; an argument given again replaces the saved one. `envi.cmd` is the
Windows shortcut for `python -m envi`, which also has `prepare` (web files, dataset and tokens for
the public build) and `review`. Do not prepare while a run is unfinished: it replaces the dataset
the run reads. Term hints are in the style dataset since 2027-01-02 (data.md).
- `--neutral-styles` reads every line as neutral; use it for the base stage. Without it the base run
  learned from web lines tagged `formal` that any other tag means sales boilerplate, and lines with a
  style tag came out as that text. Styles are taught in stage 3.
- `--hours N` saves and stops after N hours of training, for training a little at a time. Keep the
  other arguments and the dataset unchanged between sessions. A run stopped with Ctrl+C loses the
  steps since the last save (`--save-every`).
- At every save, `--chrf-lines` validation lines are translated; the checkpoint with the highest
  chrF is kept as `best.pt`, and export takes it. `--patience N` stops the run after N
  measurements without improvement.
- `--init-from RUN_DIR` starts a new run from another run's best weights (stage 3). Data tiers
  are inherited.
- The optimizer runs fused on the GPU: its step fell from 49 to 4 ms on the tiny model, while
  batching takes about 1 ms.

A run without `--pairs` reads the training set from `data/dataset/<tier>/tokens-spm<size>/`,
made once (`python -I -m envi.train.cache TIER SIZE`, or by the run itself) and mapped from
disk; it is made again when the dataset or tokenizer changes.

Tiny run (2026-12-27): 499,700 pairs (all 44,406 synthetic), 8 epochs, 24,368 steps, well under
an hour on one GPU, about 75,000 target tokens per second with the GPU only partly loaded.
Validation loss 1.48.

Base run (finished 2027-01-01): full model, 31 million pairs, 3 epochs, 179,327 steps, about 30
hours on one GPU, validation chrF 61.08.

## Dialogue and style stage
`python -m envi styles` writes `data/dataset/public-styles/`: every synthetic line (DeepSeek scenes
and reviewed stories) four times (`--repeat`), and as many web lines (`--web-ratio`) drawn at
random from the public dataset, which is only read. Web lines are read as neutral. Validation holds
synthetic scenes the run does not train on and the web validation lines of the base stage. Then:

`.\envi train styles --size full --data public-styles --init-from runs/public/base --epochs 3
--batch-tokens 6000 --accumulate 8 --lr 2e-4 --warmup 500 --save-every 500`

`--data` names a folder under `data/dataset/`. The first set has 1.0 million pairs, about 1,550
steps an epoch. Its chrF is not comparable with the base stage's: the validation lines differ.

## Cost
The base stage is estimated at several days of continuous GPU time. This is unmeasured; the
tiny run records throughput and the estimate is revised before stage 2.

## Required tests
- The model overfits 100 pairs to near-exact output.
- Resuming from a checkpoint matches an uninterrupted run within tolerance.
- No pair in validation or test sets appears in training data.
- A public run rejects personal-tier data and checkpoints.
- Exported model output matches the PyTorch model on fixed inputs before quantization.
