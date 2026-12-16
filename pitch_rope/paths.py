"""The one place that knows where things live.

Every path in the repository is derived from a single root directory. The root is, in order of precedence:

1. the ``--root`` command-line flag of an entry point,
2. the ``root:`` key of its YAML config,
3. the environment variable ``PITCH_ROPE_ROOT``.

Layout below the root (all names are fixed here, nowhere else)::

    <root>/models/<model name>/                  base checkpoints (Qwen2.5-Omni-7B)
    <root>/heads/salience_head.pt                frozen polyphonic pitch front end
    <root>/data/synthetic/pitch_tasks/           17 pitch tasks, feature-extracted, one <split>.pt each
    <root>/data/synthetic/extra_tasks/           note naming / counting tasks and the dyad monitor sets
    <root>/data/replay/raw/                      downloaded replay corpora and TTS audio
    <root>/data/replay/manifests/                per-category manifests written by the preparation scripts
    <root>/data/replay/targets/                  base-model answers (self-distillation targets)
    <root>/data/replay/features/                 featurised replay data read by train.py
    <root>/data/nsynth/                          NSynth train / valid
    <root>/data/benchmarks/                      PitchBench, MusicListenBench, general benchmarks
    <root>/data/soundfonts/                      FluidR3_GM.sf2
    <root>/runs/<run name>/                      training output (lora/, fusion.pt, fusion_config.json, log.jsonl, ...)
    <root>/eval/<run name>/                      evaluation output
    <root>/third_party/                          IFEval checker and nltk data

Any individual path can still be overridden explicitly on a command line; the defaults come from :class:`Paths`.
"""

from __future__ import annotations

import os
from typing import Optional

ENV_VAR = "PITCH_ROPE_ROOT"
BASE_MODEL = "Qwen2.5-Omni-7B"


def resolve_root(cli: Optional[str] = None, config: Optional[str] = None) -> str:
    root = cli or config or os.environ.get(ENV_VAR)
    if not root:
        raise SystemExit(f"no root directory: pass --root, set `root:` in the config, or export {ENV_VAR}")
    return os.path.abspath(os.path.expanduser(root))


class Paths:
    """All locations below one root. Construct with ``Paths(resolve_root(args.root, cfg.get('root')))``."""

    def __init__(self, root: str, overrides: Optional[dict] = None):
        """``overrides``: optional ``{location name: path}`` for individual locations (e.g. ``pitch_tasks``)."""
        self.root = os.path.abspath(root)
        self.overrides = dict(overrides or {})

    def _j(self, *parts: str) -> str:
        return os.path.join(self.root, *parts)

    def _o(self, name: str, default: str) -> str:
        return os.path.abspath(os.path.expanduser(self.overrides[name])) if self.overrides.get(name) else default

    # models and frozen heads
    def model(self, name: str = BASE_MODEL) -> str:
        return self._j("models", name)

    @property
    def salience_head(self) -> str:
        return self._o("salience_head", self._j("heads", "salience_head.pt"))

    # synthetic pitch data
    @property
    def pitch_tasks(self) -> str:
        return self._o("pitch_tasks", self._j("data", "synthetic", "pitch_tasks"))

    @property
    def extra_tasks(self) -> str:
        return self._o("extra_tasks", self._j("data", "synthetic", "extra_tasks"))

    # replay
    @property
    def replay_raw(self) -> str:
        return self._o("replay_raw", self._j("data", "replay", "raw"))

    @property
    def replay_manifests(self) -> str:
        return self._o("replay_manifests", self._j("data", "replay", "manifests"))

    @property
    def replay_tts(self) -> str:
        return self._o("replay_tts", self._j("data", "replay", "raw", "tts"))

    @property
    def replay_targets(self) -> str:
        return self._o("replay_targets", self._j("data", "replay", "targets"))

    @property
    def replay_features(self) -> str:
        return self._o("replay_features", self._j("data", "replay", "features"))

    # real recordings used for evaluation and for the front end
    @property
    def nsynth(self) -> str:
        return self._o("nsynth", self._j("data", "nsynth"))

    @property
    def nsynth_train(self) -> str:
        return self._o("nsynth_train", self._j("data", "nsynth", "nsynth-train"))

    @property
    def nsynth_valid(self) -> str:
        return self._o("nsynth_valid", self._j("data", "nsynth", "nsynth-valid"))

    @property
    def nsynth_zeroshot(self) -> str:
        return self._o("nsynth_zeroshot", self._j("data", "nsynth", "zeroshot"))

    @property
    def benchmarks(self) -> str:
        return self._o("benchmarks", self._j("data", "benchmarks"))

    def benchmark(self, name: str) -> str:
        return self._j("data", "benchmarks", name)

    @property
    def soundfont(self) -> str:
        return self._o("soundfont", self._j("data", "soundfonts", "FluidR3_GM.sf2"))

    @property
    def third_party(self) -> str:
        return self._o("third_party", self._j("third_party"))

    # runs and evaluation output
    def run(self, name: str) -> str:
        return self._j("runs", name)

    def eval_out(self, name: str) -> str:
        return self._j("eval", name)

    def ensure(self, path: str) -> str:
        os.makedirs(path, exist_ok=True)
        return path


def from_args(args, cfg: Optional[dict] = None) -> Paths:
    """Paths from an argparse namespace carrying an optional ``root`` and an optional config mapping."""
    return Paths(resolve_root(getattr(args, "root", None), (cfg or {}).get("root")), (cfg or {}).get("paths"))
