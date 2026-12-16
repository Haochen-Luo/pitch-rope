#!/usr/bin/env python3
"""Spoken user questions (English / Chinese) for the replay data, synthesised with the Qwen2.5-Omni talker.

    python data/replay/synthesize_questions.py                        # one process, all questions
    CUDA_VISIBLE_DEVICES=<g> python data/replay/synthesize_questions.py --shard <k>/<n>   # one process per GPU
    python data/replay/synthesize_questions.py --merge                # after all shards finished

Input: the prompts of the Magpie manifests (spoken_qa_en, dev_spoken_en, spoken_qa_zh, dev_spoken_zh; fields id, lang,
text, written by ``prepare_manifests.py magpie``). Output, below <root>/data/replay/raw/tts: <id>.wav (16 kHz mono PCM16)
whose spoken words are exactly the text, plus manifest.jsonl: id, lang, text, voice, duration, asr_text, err_rate, keep,
seed, tries, n_codes, hit_cap.

How (the talker is not reimplemented): Qwen2_5OmniForConditionalGeneration.generate runs thinker.generate, then feeds
the talker the prompt's (embedding + last hidden state) and, one per step, the (embedding + last hidden state) of each
reply token, then decodes the codec tokens with token2wav. Here thinker.generate is swapped, for the call only, for one
teacher-forced forward pass over  system + user "read this aloud: <text>" + assistant turn whose content is exactly
<text>, returning the per-step hidden-state structure generate would return. The library's own talker / token2wav code
(including its batched-row EOS handling) then speaks the forced text. Talker sampling = library defaults (top-k 40,
top-p 0.8, T 0.9, repetition penalty 1.05), seeded per batch; 24 kHz -> 16 kHz with librosa; no pitch shift. Voices
Ethan / Chelsie (spk_dict.pt) alternate within each language in input order.

Verification: each clip (the exact PCM16 samples written) is transcribed by the base thinker (speech-recognition system
prompt, greedy) and scored with normalised WER (en) / CER (zh) plus spoken-form equivalences (numbers, contractions,
%, & ...; see spoken_variants). Clips with err_rate > --max-err (0.10) are re-synthesised with a new seed in a later
pass (full batches), up to --retries times, keeping the attempt with the lower error; still above -> keep=false.

Resumable: ids already in manifest*.jsonl are skipped (and pending retries resumed); a manifest may hold several lines
per id, the last one counts. With --shard k/n (items i % n == k) each process appends to manifest.shard<k>of<n>.jsonl;
--merge then rescores and writes manifest.jsonl (one line per id, input order) and prints the summary.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import re
import sys
import time
import unicodedata
import zlib
from types import SimpleNamespace
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from pitch_rope.paths import from_args  # noqa: E402
from pitch_rope.prompts import SYSTEM  # noqa: E402

MANIFESTS = ("spoken_qa_en", "dev_spoken_en", "spoken_qa_zh", "dev_spoken_zh")
ASR_PROMPT = {"en": "Transcribe the English audio into text without any punctuation marks.",
              "zh": "请将这段中文语音转换为纯文本，去掉标点符号。"}
# With the Qwen system prompt, a spoken *question* + ASR prompt gets answered instead of transcribed; the speech
# recognition system prompt keeps the thinker transcribing.
ASR_SYSTEM = "You are a speech recognition model."
READ_PROMPT = {"en": "Read the following text aloud, word for word:\n{text}",
               "zh": "请逐字朗读下面这段文字：\n{text}"}
VOICES = ("Ethan", "Chelsie")
TALKER_SR, OUT_SR = 24000, 16000
CODEC_EOS = (8292, 8294)  # talker_eos_token_id default of Qwen2_5OmniForConditionalGeneration.generate


def read_jsonl(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- scoring
def norm_en(s: str) -> List[str]:
    s = unicodedata.normalize("NFKC", s).lower().replace("-", " ")
    s = re.sub(r"[^\w\s']", " ", s)
    s = re.sub(r"(?<!\w)'|'(?!\w)", " ", s)
    return s.split()


def norm_zh(s: str) -> List[str]:
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[^\w]", "", s)  # drops punctuation and spaces; keeps CJK, latin letters, digits
    return list(s)


def edits(ref: List[str], hyp: List[str]) -> int:
    d = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(hyp) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev = cur
    return d[len(hyp)]


# normalisation plus the spoken-form equivalences a TTS -> ASR round trip needs: apostrophes ("today's" = "today s" =
# "todays"), digits read as words ("5G" = "five g", "2023" = "twenty twenty three" / "two thousand twenty three" /
# "two zero two three"; zh "2023" = "二零二三" / "两千零二十三"), decimals, %, &, +, $ and English ordinals. Both sides get
# every variant; the error is the minimum over the pairs.
EN_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
           "seventeen eighteen nineteen").split()
EN_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
EN_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
          "twelve": "twelfth"}
ZH_D = "零一二三四五六七八九"
CLITICS = {"s", "t", "re", "ll", "ve", "d", "m"}
# the ASR writes contractions out ("I'm" -> "i am"): expand them on both sides, also when the apostrophe is missing
CONTRACTIONS = [(r"\bcan't\b", "can not"), (r"\bwon't\b", "will not"), (r"\bshan't\b", "shall not"), (r"n't\b", " not"),
                (r"'m\b", " am"), (r"'re\b", " are"), (r"'ve\b", " have"), (r"'ll\b", " will"), (r"'d\b", " would"),
                (r"\blet's\b", "let us"), (r"\b(it|that|what|there|here|he|she|who|where|how)'s\b", r"\1 is")]
NO_APOSTROPHE = {"dont": "do not", "doesnt": "does not", "didnt": "did not", "isnt": "is not", "arent": "are not",
                 "wasnt": "was not", "werent": "were not", "havent": "have not", "hasnt": "has not", "hadnt": "had not",
                 "cant": "can not", "cannot": "can not", "couldnt": "could not", "wouldnt": "would not",
                 "shouldnt": "should not", "im": "i am", "youre": "you are", "theyre": "they are", "ive": "i have",
                 "youve": "you have", "weve": "we have", "theyve": "they have", "thats": "that is", "whats": "what is",
                 "lets": "let us"}
MAX_VARIANTS = 16


def en_card(n: int, and_: bool = False) -> str:
    if n < 20:
        return EN_ONES[n]
    if n < 100:
        return EN_TENS[n // 10] + ("" if n % 10 == 0 else " " + EN_ONES[n % 10])
    if n < 1000:
        return EN_ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else (" and " if and_ else " ") + en_card(n % 100))
    for div, name in ((10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= div:
            return en_card(n // div, and_) + " " + name + ("" if n % div == 0 else " " + en_card(n % div, and_))
    raise ValueError(n)


def en_number_variants(s: str) -> List[str]:
    if len(s) > 15:
        return [" ".join(EN_ONES[int(c)] for c in s)]
    n = int(s)
    v = [en_card(n), " ".join(EN_ONES[int(c)] for c in s), en_card(n, and_=True)]
    hi, lo = divmod(n, 100)
    if len(s) == 4 and s[0] != "0" and not (hi % 10 == 0 and lo < 10):  # years: 1900, 1990, 2023 (not 2000, 2005)
        v.append(en_card(hi) + " " + ("hundred" if lo == 0 else en_card(lo) if lo >= 10 else "oh " + EN_ONES[lo]))
    return list(dict.fromkeys(v))


def en_ordinal(m) -> str:
    w = en_card(int(m.group(1))).split()
    last = w[-1]
    w[-1] = EN_ORD.get(last, last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return " " + " ".join(w) + " "


def zh_card(n: int) -> str:
    def four(k: int) -> str:
        s, zero = "", False
        for div, u in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
            d = k // div % 10
            if d:
                s += ("零" if zero else "") + ZH_D[d] + u
                zero = False
            elif s:
                zero = True
        return s

    if n == 0:
        return "零"
    hi, lo = divmod(n, 10 ** 4)
    s = (zh_card(hi) + "万") if hi else ""
    if lo:
        s += ("零" if hi and lo < 1000 else "") + four(lo)
    return s[1:] if s.startswith("一十") else s


def zh_number_variants(s: str) -> List[str]:
    v = []
    if len(s) <= 12:
        c = zh_card(int(s))
        v += [c, c.replace("二千", "两千").replace("二百", "两百").replace("二万", "两万")]
    return list(dict.fromkeys(v + ["".join(ZH_D[int(c)] for c in s)]))


def _expand(parts: List, joiner: str) -> List[str]:
    """parts: strings and lists of alternatives -> up to MAX_VARIANTS joined strings (later numbers: first variant)."""
    outs = [""]
    for p in parts:
        alts = [p] if isinstance(p, str) else p
        outs = [o + joiner + a for o in outs for a in (alts if len(outs) * len(alts) <= MAX_VARIANTS else alts[:1])]
    return outs


def spoken_variants(lang: str, text: str) -> List[List[str]]:
    s = unicodedata.normalize("NFKC", text).lower().replace("’", "'").replace("‘", "'")
    s = s.replace("_", " ")  # fill-in blanks "____" are silent; snake_case is read as words ("_" is \w for norm_*)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)  # 1,000
    if lang == "zh":
        s = re.sub(r"(\d+(?:\.\d+)?)%", r"百分之\1", s).replace("+", "加").replace("=", "等于")
        s = re.sub(r"(\d)\.(\d)", r"\1点\2", s)
        parts = [zh_number_variants(t) if t.isdigit() else t for t in re.split(r"(\d+)", s) if t]
        return [norm_zh(v) for v in _expand(parts, "")]
    for pat, rep in CONTRACTIONS:
        s = re.sub(pat, rep, s)
    s = re.sub(r"\$(\d+(?:\.\d+)?)", r"\1 dollars", s)
    s = re.sub(r"(\d)\.(\d)", r"\1 point \2", s)
    s = s.replace("%", " percent ").replace("&", " and ").replace("+", " plus ").replace("=", " equals ").replace("'", "")
    s = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", en_ordinal, s)
    s = re.sub(r"(?<=\d)(?=[a-z])|(?<=[a-z])(?=\d)", " ", s)  # 5g -> 5 g, gpt4 -> gpt 4
    words: List[str] = []
    for w in norm_en(s):
        if w in CLITICS and words:  # "today s" -> "todays" (apostrophe already dropped on the other side)
            words[-1] += w
        else:
            words.append(w)
    words = " ".join(NO_APOSTROPHE.get(w, w) for w in words).split()
    parts = [en_number_variants(w) if w.isdigit() else w for w in words]
    return [v.split() for v in _expand(parts, " ")]


def join_compounds(words: List[str], other: set) -> List[str]:
    """Join adjacent words whose concatenation is a word of the other side ("web sockets" vs "websockets")."""
    out, i = [], 0
    while i < len(words):
        if i + 1 < len(words) and words[i] + words[i + 1] in other:
            out.append(words[i] + words[i + 1])
            i += 2
        else:
            out.append(words[i])
            i += 1
    return out


def err_rate(lang: str, ref: str, hyp: str) -> float:
    """Normalised WER (en, words) / CER (zh, characters), minimised over spoken-form variants of both sides."""
    best = float("inf")
    for r in spoken_variants(lang, ref):
        for h in spoken_variants(lang, hyp):
            r2, h2 = (join_compounds(r, set(h)), join_compounds(h, set(r))) if lang == "en" else (r, h)
            best = min(best, edits(r2, h2) / max(1, len(r)))
    return best


class OmniTTS:
    def __init__(self, model_dir: str):
        import torch
        from transformers import AutoTokenizer, Qwen2_5OmniForConditionalGeneration, WhisperFeatureExtractor

        self.torch = torch
        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16).to("cuda").eval()
        # tokenizer + Whisper feature extractor directly (the processor needs torchvision + Pillow for its image part)
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.fe = WhisperFeatureExtractor.from_pretrained(model_dir)
        self.audio_id = self.tok.convert_tokens_to_ids("<|AUDIO|>")
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.convert_tokens_to_ids("<|endoftext|>")
        self.forced: List[List[int]] = []
        self.codes = None

    # ------------------------------------------------------------ synthesis
    def text_ids(self, text: str) -> List[int]:
        return self.tok(text, add_special_tokens=False).input_ids

    def _forced_thinker_generate(self, input_ids=None, attention_mask=None, **_):
        """Stand-in for thinker.generate(output_hidden_states=True, return_dict_in_generate=True): the 'generated'
        tokens are self.forced[row] + <|im_end|>; hidden_states[0] covers the prompt, hidden_states[i] the reply token
        i-1, each as (input embeddings, last hidden state) -- the only two entries generate's talker code reads."""
        torch = self.torch
        B, P = input_ids.shape
        T = max(len(t) for t in self.forced)
        dev = input_ids.device
        gen = torch.full((B, T + 1), self.pad, dtype=torch.long, device=dev)
        gmask = torch.zeros((B, T), dtype=attention_mask.dtype, device=dev)
        for r, t in enumerate(self.forced):
            gen[r, :len(t)] = torch.tensor(t, device=dev)
            gen[r, len(t)] = self.im_end
            gmask[r, :len(t)] = 1
        out = self.model.thinker(input_ids=torch.cat([input_ids, gen[:, :T]], 1),
                                 attention_mask=torch.cat([attention_mask, gmask], 1),
                                 output_hidden_states=True, use_cache=False)
        emb, last = out.hidden_states[0], out.hidden_states[-1]
        hs = [(emb[:, :P], last[:, :P])] + [(emb[:, P + i:P + i + 1], last[:, P + i:P + i + 1]) for i in range(T)]
        return SimpleNamespace(sequences=torch.cat([input_ids, gen], 1), hidden_states=tuple(hs))

    @contextlib.contextmanager
    def _patched(self):
        m = self.model
        talker_generate = m.talker.generate

        def recording_talker_generate(*a, **k):
            r = talker_generate(*a, **k)
            self.codes = r[:, k["input_ids"].shape[1]:]
            return r

        m.thinker.generate = self._forced_thinker_generate
        m.talker.generate = recording_talker_generate
        try:
            yield
        finally:  # drop the instance attributes, the class methods come back
            del m.thinker.generate
            del m.talker.generate

    def synth(self, items: List[Dict], voice: str, seed: int, cap: int) -> List[Dict]:
        """One talker batch (one voice). Returns per item: wav (float32 16 kHz, PCM16-quantised), n_codes, hit_cap."""
        torch = self.torch
        import librosa

        prompts = [self.tok(f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"
                            + READ_PROMPT[it["lang"]].format(text=it["text"].strip())
                            + "<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).input_ids for it in items]
        P = max(map(len, prompts))
        ids = torch.full((len(items), P), self.pad, dtype=torch.long)
        am = torch.zeros((len(items), P), dtype=torch.long)
        for r, p in enumerate(prompts):  # left padding
            ids[r, P - len(p):] = torch.tensor(p)
            am[r, P - len(p):] = 1
        self.forced = [it["tok"] for it in items]
        torch.manual_seed(seed)
        with self._patched():
            _, wavs = self.model.generate(input_ids=ids.cuda(), attention_mask=am.cuda(), speaker=voice,
                                          thinker_eos_token_id=self.im_end, talker_max_new_tokens=cap)
        if len(items) == 1:
            wavs = [wavs]
        out = []
        for r, w in enumerate(wavs):
            c = self.codes[r].tolist()
            n = next((k for k, x in enumerate(c) if x in CODEC_EOS), len(c))
            w = librosa.resample(w.float().cpu().numpy(), orig_sr=TALKER_SR, target_sr=OUT_SR)
            q = np.clip(np.round(w * 32767.0), -32768, 32767).astype(np.int16)
            out.append({"wav": q.astype(np.float32) / 32768.0, "n_codes": n, "hit_cap": n >= len(c)})
        return out

    # ------------------------------------------------------------ verification
    def transcribe(self, wavs: List[np.ndarray], langs: List[str], max_new: int) -> List[str]:
        """Base thinker ASR, greedy: system ASR_SYSTEM, user: <audio> ASR_PROMPT[lang]."""
        torch = self.torch
        feats = self.fe(wavs, sampling_rate=OUT_SR, return_attention_mask=True, padding="longest", truncation=False,
                        return_tensors="pt")
        mel_lens = feats["attention_mask"].sum(-1)
        n_audio = ((mel_lens - 1) // 2 + 1 - 2) // 2 + 1  # Qwen2.5-Omni audio tower output length
        pre = self.tok(f"<|im_start|>system\n{ASR_SYSTEM}<|im_end|>\n<|im_start|>user\n<|audio_bos|>",
                       add_special_tokens=False).input_ids
        seqs = [pre + [self.audio_id] * int(n) + self.tok("<|audio_eos|>" + ASR_PROMPT[l] + "<|im_end|>\n<|im_start|>assistant\n",
                                                          add_special_tokens=False).input_ids
                for n, l in zip(n_audio, langs)]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), self.pad, dtype=torch.long)
        am = torch.zeros((len(seqs), L), dtype=torch.long)
        for r, s in enumerate(seqs):  # left padding
            ids[r, L - len(s):] = torch.tensor(s)
            am[r, L - len(s):] = 1
        out = self.model.thinker.generate(input_ids=ids.cuda(), attention_mask=am.cuda(),
                                          input_features=feats["input_features"].to("cuda", torch.bfloat16),
                                          feature_attention_mask=feats["attention_mask"].cuda(),
                                          max_new_tokens=max_new, do_sample=False, eos_token_id=self.im_end,
                                          pad_token_id=self.pad)
        return [t.strip() for t in self.tok.batch_decode(out[:, L:], skip_special_tokens=True)]


# ---------------------------------------------------------------- driver
def assign_voices(items: List[Dict]) -> None:
    count: Dict[str, int] = {}
    for it in items:
        if it["lang"] not in READ_PROMPT:
            raise ValueError(f"{it['id']}: lang must be en or zh, got {it['lang']!r}")
        k = count.get(it["lang"], 0)
        it["voice"] = VOICES[k % 2]
        count[it["lang"]] = k + 1


def done_records(out: str) -> Dict[str, Dict]:
    done = {}
    for p in sorted(glob.glob(os.path.join(out, "manifest*.jsonl"))):
        for r in read_jsonl(p):
            done[r["id"]] = r
    return done


def summarize(recs: List[Dict]) -> str:
    lines = []
    for lang in ("en", "zh"):
        rs = [r for r in recs if r["lang"] == lang]
        if not rs:
            continue
        keep = sum(r["keep"] for r in rs)
        dur = sum(r["duration"] for r in rs)
        lines.append(f"{lang}: {len(rs)} clips, keep {keep} ({100 * keep / len(rs):.1f}%), mean err "
                     f"{100 * float(np.mean([r['err_rate'] for r in rs])):.2f}%, {dur / 3600:.2f} h "
                     f"(kept {sum(r['duration'] for r in rs if r['keep']) / 3600:.2f} h), retried "
                     f"{sum(r['tries'] > 1 for r in rs)}, hit cap {sum(r['hit_cap'] for r in rs)}")
    return "\n".join(lines)


def merge(args, out: str, items: List[Dict]) -> None:
    done = done_records(out)
    recs = [done[it["id"]] for it in items if it["id"] in done]
    changed = 0
    for r in recs:  # rescore from the stored transcript with the current scorer and --max-err
        e = round(err_rate(r["lang"], r["text"], r["asr_text"]), 4)
        changed += e != r["err_rate"]
        r["err_rate"], r["keep"] = e, e <= args.max_err
    print(f"[merge] rescored: {changed} err_rate values changed")
    with open(os.path.join(out, "manifest.jsonl.tmp"), "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(os.path.join(out, "manifest.jsonl.tmp"), os.path.join(out, "manifest.jsonl"))
    print(f"[merge] {len(recs)}/{len(items)} items in {os.path.join(out, 'manifest.jsonl')}")
    print(summarize(recs))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--model", default="Qwen2.5-Omni-7B")
    p.add_argument("--batch", type=int, default=48, help="items per talker batch (one voice, one language)")
    p.add_argument("--max-err", type=float, default=0.10, help="keep only clips with ASR WER/CER <= this")
    p.add_argument("--retries", type=int, default=1, help="re-synthesis attempts (new seed) for clips above --max-err")
    p.add_argument("--cap-base", type=int, default=100, help="talker code cap = base + per_token x longest text (tokens)")
    p.add_argument("--cap-per-token", type=int, default=40)
    p.add_argument("--shard", default="0/1", help="k/n: this process does items i %% n == k")
    p.add_argument("--merge", action="store_true", help="rescore, write manifest.jsonl from all manifests, summarise")
    args = p.parse_args()
    paths = from_args(args)

    items = []
    for name in MANIFESTS:
        items += [{"id": r["id"], "lang": r["lang"], "text": r["text"]}
                  for r in read_jsonl(os.path.join(paths.replay_manifests, f"{name}.jsonl"))]
    assert len({it["id"] for it in items}) == len(items), "ids must be unique"
    assign_voices(items)
    out = paths.ensure(paths.replay_tts)
    if args.merge:
        return merge(args, out, items)
    k, n = map(int, args.shard.split("/"))
    mine = [it for i, it in enumerate(items) if i % n == k]
    latest = done_records(out)  # last record per id (a retry appends a newer one)
    man_path = os.path.join(out, "manifest.jsonl" if n == 1 else f"manifest.shard{k}of{n}.jsonl")

    def todo_for(attempt: int) -> List[Dict]:
        if attempt == 0:
            return [it for it in mine if it["id"] not in latest]
        return [it for it in mine if it["id"] in latest and latest[it["id"]]["err_rate"] > args.max_err
                and latest[it["id"]]["tries"] == attempt]

    n_new, n_retry = len(todo_for(0)), sum(len(todo_for(a)) for a in range(1, 1 + args.retries))
    print(f"[tts] shard {k}/{n}: {len(mine)} items, {len(mine) - n_new} already done, {n_new} to do, "
          f"{n_retry} pending retries", flush=True)
    if not n_new and not n_retry:
        return

    import soundfile as sf
    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()
    tts = OmniTTS(paths.model(args.model))
    print(f"[tts] model loaded in {time.time() - t0:.0f}s", flush=True)

    def make_batches(todo: List[Dict]) -> List[List[Dict]]:
        """One voice and one language per batch, similar lengths (a talker batch runs until its longest row ends)."""
        for it in todo:
            it.setdefault("tok", tts.text_ids(it["text"].strip()))
        todo = sorted(todo, key=lambda it: (it["voice"], it["lang"], len(it["tok"])))
        batches, cur = [], []
        for it in todo:
            if cur and (len(cur) == args.batch or (cur[0]["voice"], cur[0]["lang"]) != (it["voice"], it["lang"])):
                batches.append(cur)
                cur = []
            cur.append(it)
        return batches + ([cur] if cur else [])

    t_start = time.time()
    n_done = 0
    with open(man_path, "a", encoding="utf-8") as man:
        # pass 0 synthesises every new item; pass a >= 1 re-synthesises (new seed, full batches) the items still above
        # --max-err after a attempts, keeping whichever attempt has the lower error
        for attempt in range(1 + args.retries):
            batches = make_batches(todo_for(attempt))
            total = sum(map(len, batches))
            for bi, batch in enumerate(batches):
                seed = (zlib.crc32(batch[0]["id"].encode()) + 7919 * attempt) % 2**31
                maxtok = max(len(it["tok"]) for it in batch)
                res = tts.synth(batch, batch[0]["voice"], seed, args.cap_base + args.cap_per_token * maxtok)
                hyps = tts.transcribe([r["wav"] for r in res], [it["lang"] for it in batch], max_new=min(256, 2 * maxtok + 32))
                for it, r, h in zip(batch, res, hyps):
                    e = err_rate(it["lang"], it["text"], h)
                    prev = latest.get(it["id"])
                    if prev is None or e < prev["err_rate"]:
                        path = os.path.join(out, f"{it['id']}.wav")
                        sf.write(path + ".tmp", r["wav"], OUT_SR, subtype="PCM_16", format="WAV")
                        os.replace(path + ".tmp", path)
                        rec = {"id": it["id"], "lang": it["lang"], "text": it["text"], "voice": it["voice"],
                               "duration": round(len(r["wav"]) / OUT_SR, 3), "asr_text": h, "err_rate": round(e, 4),
                               "keep": e <= args.max_err, "seed": seed, "n_codes": r["n_codes"], "hit_cap": r["hit_cap"]}
                    else:
                        rec = dict(prev)
                    rec["tries"] = attempt + 1
                    man.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    latest[it["id"]] = rec
                man.flush()
                n_done += len(batch)
                kept = sum(latest[it["id"]]["keep"] for it in mine if it["id"] in latest)
                print(f"[tts] pass {attempt} batch {bi + 1}/{len(batches)} ({batch[0]['voice']}, {batch[0]['lang']}, "
                      f"{len(batch)} items): shard keep {kept}, {(time.time() - t_start) / n_done:.2f} s/clip", flush=True)
    print(summarize([latest[it["id"]] for it in mine if it["id"] in latest]), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
