# Pitch-RoPE: Hearing Notes, Missing Melodies

**Why frontier audio models need relational pitch geometry**
Haochen Luo · Qi Liu

**[Project page](https://haochen-luo.github.io/pitch-rope/)** · **[Paper (PDF)](https://haochen-luo.github.io/pitch-rope/assets/paper.pdf)** · **[arXiv](https://arxiv.org/abs/2612.25128)**

![Pitch-RoPE](assets/img/og_preview.png)

Frontier audio models hear single notes well, yet the *distances* between notes (intervals, chords, melodies) remain hard for them. Pitch-RoPE gives an audio language model that sense of distance natively, from the sound itself:

- **Log-frequency rotary attention.** Attention rotates with pitch, applied to queries, keys and values, so intervals are exactly invariant to a change of key.
- **Third-order chroma bispectrum.** It tells major from minor, which no pairwise feature can do.
- **Height channel and a learned question switch.** Absolute pitch stays available, and the side stream is turned on only for questions that need it.

On Qwen2.5-Omni-7B, with the same training data:

- melodic interval accuracy rises from 46.3% to 93.6%;
- on real guitar recordings, the model matches melodies and chords 82.9% / 83.1% of the time, after training only on four synthetic waveforms;
- speech and general audio benchmarks are unchanged;
- no extra context tokens are needed.

The same recipe transfers unchanged to Audio Flamingo 3 and Gemma 4 E4B.

## Code

The code is on the [main branch](https://github.com/Haochen-Luo/pitch-rope); this branch hosts the project page.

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

## Credits

PitchBench clips are rendered with the official PitchBench generator and the FluidR3_GM soundfont (MIT). Guitar clips come from MusicListenBench (Apache-2.0), whose real-recording audio is derived from GuitarSet (CC BY-NC 4.0).
