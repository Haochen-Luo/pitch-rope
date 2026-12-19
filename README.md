# Pitch-RoPE: Hearing Notes, Missing Melodies

Haochen Luo, Qi Liu. *Hearing Notes, Missing Melodies: Why Frontier Audio Models Need Relational Pitch Geometry.*

**[Project page](https://haochen-luo.github.io/pitch-rope/)** · **[Paper (PDF)](https://haochen-luo.github.io/pitch-rope/assets/paper.pdf)** · **[arXiv](https://arxiv.org/abs/2612.25128)** · **[Weights](https://huggingface.co/HaochenLuo/pitch-rope-qwen2.5-omni-7b)**

Code for Pitch-RoPE on Qwen2.5-Omni-7B: pitch enters the model as a rotation on queries, keys and values
(log-frequency phases), so relational pitch tokens are exactly invariant to transposition. This repository trains the
main model (Pitch-RoPE) and the same-data SFT baseline, consolidates the question switch, and evaluates on PitchBench,
MusicListenBench, the NSynth zero-shot test and general benchmarks. Weights of the evaluated 7B model are on
[Hugging Face](https://huggingface.co/HaochenLuo/pitch-rope-qwen2.5-omni-7b).

## Layout of the code

```
pitch_rope/            library
  encoder.py             Pitch-RoPE relational encoder (rotations, chroma bispectrum, height channel)
  frontend.py            polyphonic pitch front end: harmonic CQT + shift-equivariant salience head
  fusion.py              dual-stream fusion module, router, norm cap, counterfactual height
  question_switch.py     question feature (frozen LLM) and gate read-out for the question switch
  questions.py, pitch_tasks.py, synth.py   question wordings, task generators, tone synthesis
  prompts.py, backbone.py, runtime.py      prompt layout + scoring, frozen Qwen pieces, run loading
  paths.py               the only place that knows where files live
train.py               training: Pitch-RoPE (configs/qwen25omni7b.yaml) or SFT baseline (configs/qwen25omni7b_sft.yaml)
consolidate.py         consolidate the question switch into a linear read-out and install it as a new run
data/                  build_pitch_data.py, train_frontend.py, replay/ (download, manifests, TTS, targets, features)
eval/                  pitchbench.py, musiclistenbench.py, nsynth_zeroshot.py, general.py, score_general.py, download_general.py
tests/                 unit tests, path check
```

## Install

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt              # pinned to the versions of the reported runs
pip install -r requirements-pitchbench.txt   # separate venv for the PitchBench client; needs libfluidsynth
```

Torch 2.13 / transformers 5.24 are very recent; the code was not tried on older versions.

## One root directory

Every path derives from one root: `--root`, else `root:` in the config, else `$PITCH_ROPE_ROOT`.

```
export PITCH_ROPE_ROOT=/path/to/root
<root>/models/Qwen2.5-Omni-7B/          base checkpoint (Hugging Face / ModelScope "Qwen/Qwen2.5-Omni-7B")
<root>/heads/salience_head.pt           frozen pitch front end (trained by data/train_frontend.py)
<root>/data/synthetic/pitch_tasks/      <split>.pt, built by data/build_pitch_data.py
<root>/data/synthetic/extra_tasks/      counting / note-naming tasks and dyad monitor sets
<root>/data/replay/{raw,manifests,targets,features}/
<root>/data/nsynth/{nsynth-train,nsynth-valid,zeroshot}/
<root>/data/benchmarks/{PitchBench,PitchBench_subset240,MusicListenBench,general}/
<root>/data/soundfonts/FluidR3_GM.sf2
<root>/runs/<run name>/                 training output (lora/, fusion.pt, fusion_config.json, log.jsonl, results.json)
<root>/eval/<run name>/                 evaluation output
<root>/third_party/                     IFEval checker, nltk data
```

Individual locations can be overridden under `paths:` in a config (see `pitch_rope/paths.py`).
`python tests/check_no_paths.py` fails if any hard-coded path is left in the repository.

## What to download

* Base model: Qwen2.5-Omni-7B into `<root>/models/`.
* NSynth (train and valid, jsonwav) into `<root>/data/nsynth/` (front-end training, zero-shot test).
* Replay corpora: `python data/replay/download.py` (LibriSpeech train-clean-100, AISHELL-1, Clotho, Magpie).
* Benchmarks: PitchBench (`pip install pitchbench==0.1.6`, generates its data on first use), MusicListenBench, general
  benchmarks (`python eval/download_general.py`), the FluidR3_GM soundfont.
* Released weights: `hf download HaochenLuo/pitch-rope-qwen2.5-omni-7b --local-dir <root>` places
  `heads/salience_head.pt` and `runs/pitch_rope_7b_consolidated/` (`lora/`, `fusion.pt`, `fusion_config.json`; the
  evaluated model, training seed 0) under the root.

## Three ways to reproduce

**Tier 1, evaluate given weights.** Download the released weights (above) into the root, then run the commands in the
table below with `--run pitch_rope_7b_consolidated`.

**Tier 2, train from prepared data.** Place the prepared `data/synthetic/*` and `data/replay/features` under the root and
```
python train.py --config configs/qwen25omni7b.yaml        # run pitch_rope_7b
python train.py --config configs/qwen25omni7b_sft.yaml    # run sft_7b
python consolidate.py --run pitch_rope_7b                 # run pitch_rope_7b_consolidated (the evaluated model)
```
Seeds 1 and 2: `--set seed=1 --set run_name=pitch_rope_7b_s1`.

**Tier 3, regenerate everything.**
```
python data/train_frontend.py                       # heads/salience_head.pt (NSynth-train + synthetic clips)
python data/build_pitch_data.py                     # pitch tasks, extra tasks, dyad monitor sets (bit-identical for a seed)
python data/replay/download.py
python eval/download_general.py                     # MMAU / VoiceBench, needed for decontamination below
python data/replay/prepare_manifests.py extract     # then unpack, all-asr, clotho-score, clotho-verify,
                                                    # clotho-write --threshold 0.3, magpie (see its docstring)
python data/replay/synthesize_questions.py          # spoken questions (GPU), then --merge
python data/replay/make_targets.py                  # the base model's own answers (GPU)
python data/replay/featurize.py                     # data/replay/features
```
then Tier 2.

## Which command gives which number

| Quantity | Command |
|---|---|
| PitchBench official sample (Rel = C+D tasks, Harm = C1-C4) | `python eval/pitchbench.py evaluate --run pitch_rope_7b_consolidated --protocol official` |
| PitchBench 240-item head-to-head (D6, C3, C2, D3) | `python eval/pitchbench.py evaluate --run ... --protocol subset240` |
| MusicListenBench: clean = real/test, AccFS = real/test_flip_stay, rendered = rendered/test | `python eval/musiclistenbench.py --run ...` |
| NSynth zero-shot, 34 unseen instruments (`mean_rel8`) | `python eval/nsynth_zeroshot.py check`, then `build`, then `score --run ...` |
| General benchmarks | `python eval/general.py --run ...` (also without `--run` for the base model), then `python eval/score_general.py --freeze` once and `python eval/score_general.py --runs base sft_7b pitch_rope_7b_consolidated` |
| Same-data SFT / base rows | the same commands with `--run sft_7b` / without `--run` |

PitchBench scoring is the benchmark's own. The 240-item subset: copy the original subset directory into
`<root>/data/benchmarks/PitchBench_subset240` for an exact reproduction; `eval/pitchbench.py make-subset` rebuilds a
subset with the documented protocol (4 tasks x 60 items, seed 20261212) but cannot recover the original draw.

## Compute

Measured on one H20 (141 GB): training 8,500 steps at batch 16 takes about 12.8 h (5.4 s/step) and peaks at about
104 GB; the evaluation of one model takes minutes per benchmark. Front-end training (6,000 steps) and the synthetic data
build are small next to this; the replay data (about 45 GB of features) dominate preparation.

## Tests

```
pip install pytest
python -m pytest tests/test_pitch_rope_invariance.py     # rotation invariance, polyphonic field shift, bispectrum
python tests/check_no_paths.py                           # no hard-coded paths
```

## License

The code is released under the Apache License 2.0 (see `LICENSE`). Datasets, benchmarks and the base model keep
their own licences.

## Citation

```bibtex
@misc{luo2026hearing,
  title         = {Hearing Notes, Missing Melodies: Why Frontier Audio Models Need Relational Pitch Geometry},
  author        = {Luo, Haochen and Liu, Qi},
  year          = {2026},
  eprint        = {2612.25128},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  url           = {https://arxiv.org/abs/2612.25128}
}
```
