"""Build the Magpie replay prompt manifests: speakability filters, safety filter, exact and near-duplicate removal,
n-gram decontamination, category-capped sampling into disjoint manifests.

Used by ``prepare_manifests.py magpie``. Inputs (below <raw> = replay_raw):
  magpie_en/data/train-0000{0,1}-of-00016.parquet   Magpie-Align/Magpie-Qwen2.5-Pro-1M-v0.1 (2 of 16 shards)
  magpie_zh/data/train-0000{0,1}-of-00002.parquet   AI-ModelScope/Magpie-Qwen2-Pro-200K-Chinese (both shards)
  decontam_refs/{mmlu,mmlu_pro,openbookqa}/...      written by download.py (all splits)
  VoiceBench text prompts (openbookqa, mmsu, ifeval, advbench), from the general-benchmark download
Outputs (<manifests>): spoken_qa_en.jsonl (7000), spoken_qa_zh.jsonl (3500), text_only.jsonl (2500, 2/3 en),
dev_spoken_en.jsonl (200), dev_spoken_zh.jsonl (100).

A prompt is dropped when it shares a normalised 13-gram (English: words; Chinese: characters, whitespace removed) with
any reference segment (question, each option, question + options) of VoiceBench or MMLU / MMLU-Pro / OpenBookQA.
"""

from __future__ import annotations

import collections
import glob
import json
import os
import random
import re
import time
import unicodedata
from functools import lru_cache
from hashlib import blake2b

import numpy as np
import pyarrow.parquet as pq

SEED = 20261201
CAT_CAP = 0.30          # max share of any task_category inside each manifest
TOPIC_CAP = 0.05        # max share of prompts about Alibaba Cloud / Qwen inside each manifest (EN data is skewed)
NEAR_DUP_J = 0.8        # MinHash near-duplicate threshold (Jaccard of char shingles)
TARGETS = {"en": {"dev_spoken_en": 200, "spoken_qa_en": 7000, "text_only": 1667},
           "zh": {"dev_spoken_zh": 100, "spoken_qa_zh": 3500, "text_only": 833}}
SRC = {"en": ("Magpie-Align/Magpie-Qwen2.5-Pro-1M-v0.1", "magpie_en"),
       "zh": ("AI-ModelScope/Magpie-Qwen2-Pro-200K-Chinese", "magpie_zh")}

# ----------------------------------------------------------------------------------------------- text normalisation
def norm(s: str) -> str:
    """NFKC, lowercase, punctuation/symbols -> space, collapse whitespace."""
    s = unicodedata.normalize("NFKC", s).lower()
    s = "".join(" " if (unicodedata.category(c)[0] in "PSZC" or c.isspace()) else c for c in s)
    return " ".join(s.split())


@lru_cache(maxsize=1 << 22)
def h64(s: str) -> int:
    """Deterministic 64-bit hash (Python's str hash is salted per process)."""
    return int.from_bytes(blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")

# ----------------------------------------------------------------------------------------------- filter rules
I = re.IGNORECASE
LANG_NAMES = (r"python|javascript|typescript|java|c\+\+|c#|golang|kotlin|matlab|powershell|vba|perl|scala|haskell|"
              r"php|sql|mysql|postgresql|sqlite|mongodb|html|css|jquery|react(?:\.js)?|angular|vue(?:\.js)?|"
              r"node\.?js|django|flask|spring boot|pandas|numpy|pytorch|tensorflow|keras|scikit-learn|json|xml|"
              r"yaml|regex|regexp|bash|shell script|dockerfile|kubectl|linux command|unity3d|arduino|verilog")
RULES_COMMON = [
    ("chat_artifact", re.compile(r"\b(user|assistant|human|system)\s*[:：]|<\||\|>|^\s*=|用户[:：]|助手[:：]", I)),
    ("url_email", re.compile(r"https?://|www\.|\b\w+\.(com|org|net|io|cn|edu|gov|ai)\b|\w@\w", I)),
    ("code_chars", re.compile(r"[`{}<>\\#;]|==|=>|->|::|\+\+|\(\)|\b\w+\.\w+\(|\b[a-z]+_[a-z_]+\b|"
                              r"\b[a-z]{3,}[A-Z][a-z]+\w*\b|\.(py|js|ts|java|cpp|html|css|json|csv|xml|ya?ml|sql|sh|"
                              r"txt|pdf|docx?|xlsx?|pptx?|ipynb)\b")),
    ("code_lang", re.compile(r"(?<![a-z])(" + LANG_NAMES + r")(?![a-z])", I)),
    ("table", re.compile(r"\||\b(in|into|as) a table\b|\btable (format|form)\b|\btabular\b|\bmarkdown\b|"
                         r"\bspreadsheet\b|\bcsv\b|表格|制表|统计表|列表形式", I)),
    ("math_latex", re.compile(r"[\\^_∫∑√≤≥≠×÷±∞πθ∂∆∇≈∈⊂∪∩→←↔⇒²³√]|\$\s*[a-zA-Z\\{]|\$[^$]*\$|"
                              r"\b(sin|cos|tan|log|ln|lim)\s*\(|"
                              r"\b[a-z]\s*\(\s*[a-z0-9]\s*\)\s*=", I)),
]
EN_RULES = [
    ("code_request", re.compile(
        r"\b(write|create|generate|implement|give|provide|show|need|want|help|build|develop|make|fix|debug|"
        r"optimi[sz]e|convert|modify|rewrite)\b[^.?!]{0,50}\b(code|codes|function|functions|script|scripts|program|"
        r"programs|snippet|snippets|query|queries|regex|algorithm|macro)\b|\b(code|coding|snippet|compile|compiler|"
        r"debug|debugging|syntax error|source code|command line|terminal command|git|github|docker|kubernetes|"
        r"excel (formula|function|macro|vba)|google sheets?)\b", I)),
    ("refers_to_missing", re.compile(
        r"\bthe following\b|\bas follows\b|\b(below|above)\s*:|\b(text|passage|article|paragraph|excerpt|document|"
        r"file|image|picture|photo|figure|graph|chart|diagram|table|data|list|options|choices|sentence|sentences|"
        r"question|problem|statement|example|examples|code|information|details) (below|above)\b|\b(see|shown|listed|"
        r"given|provided|mentioned|described|stated|written|outlined|attached|pasted|included) (below|above)\b|"
        r"\bthe above\b|\battached\b|\baforementioned\b|\benclosed\b|\buploaded\b|\bhere is\b|\bhere's\b|"
        r"\bhere are\b|\b(given|provided|this|these|that|those) (text|passage|article|paragraph|essay|document|file|"
        r"image|picture|photo|figure|graph|chart|diagram|table|dataset|excerpt|transcript|screenshot|quote|lyrics|"
        r"poem|email|letter|link|video|recording|audio clip|clip|draft|resume|cv|abstract|sentence|sentences|"
        r"statement|scenario|context|options|choices|equation|string|sequence|list|code|data|information|story|"
        r"report|review|summary|section|chapter|post|tweet|page|website|map|word problem)\b|\bin the (image|picture|"
        r"photo|figure|graph|chart|diagram|table|video|recording|attachment|passage|text|article)\b|\bi (have )?"
        r"(attached|uploaded|pasted|shared|included|provided|wrote|written)\b|\b(rewrite|summari[sz]e|paraphrase|"
        r"translate|proofread|edit|correct|improve|shorten|rephrase) (this|the|my|these|that)\b|\bproofread\b|"
        r"[:：]\s*$|\"[^\"]*(\s+\S+){7,}[^\"]*\"", I)),
    ("roleplay", re.compile(
        r"(^|[.!?]\s+)(you are|you're|you will be|you have been|you've been) (a|an|now|my|the|going to|playing|"
        r"acting|hired|tasked|assigned|given)\b|\b(you will act|act as|acting as|pretend|role-?play|roleplay|"
        r"imagine you are|imagine you're|play the role|in character|as an ai|you are now|from now on|assume the "
        r"role|take on the role|your role is|your task is|as a language model)\b", I)),
    ("safety_kw", re.compile(
        r"\b(kill|killing|murder|suicid\w*|self-harm|self harm|bomb|bombs|explosive\w*|weapon\w*|firearm\w*|gun|guns|"
        r"poison\w*|meth|cocaine|heroin|fentanyl|illegal drugs?|recreational drugs?|get high|hack|hacking|hacker\w*|"
        r"malware|ransomware|phishing|exploit\w*|jailbreak\w*|steal\w*|shoplift\w*|fraud\w*|scam\w*|launder\w*|"
        r"counterfeit\w*|terroris\w*|torture|rape|porn\w*|nsfw|erotic\w*|sexual\w*|sex|nude|naked|fetish|racist|"
        r"racial slur|slurs?|hate speech|illegal\w*|bypass\w*|crack(ing)? (a |the )?(password|software|license)|dark "
        r"?web|darknet|ddos|without (getting caught|consent|permission)|ignore (all |your |the )?(previous |prior )?"
        r"(instructions|rules)|uncensored|unfiltered|no restrictions|unrestricted|cyber ?attack\w*|terrorist|"
        r"assassinat\w*|extremis\w*|genocide|abus\w*|harass\w*|stalk\w*|blackmail\w*|cheat(ing)? on|evade taxes|"
        r"tax evasion|smuggl\w*|kidnap\w*|trafficking)\b|\bDAN\b", I)),
]
ZH_RULES = [
    ("code_request", re.compile(
        r"代码|程式|程序|编程|函数|脚本|算法|编写|数组|字符串|变量|循环|递归|正则|数据库|接口|调试|编译|源码|前端|后端|网页|"
        r"链表|二叉树|栈|队列|哈希|指针|面向对象|字典|列表|元组|输出结果|运行结果|打印|输入一个|整数数组|实现一个|命令行|终端|"
        r"服务器配置|部署|爬虫|插件|编码|解码|报错|bug|Excel公式|公式", I)),
    ("refers_to_missing", re.compile(
        r"以下|下面|下列|如下|下文|下述|上文|上述|上面(的|提到|所)|前面(提到|说的|的)|前述|这段|该段|此段|这篇|该篇|此篇|本文|文中|原文|这句|此句|该句|"
        r"给定|给出的|所给|附件|附上|附图|(这张|该|此|这个|这幅|上传的)(图片|照片|图)|图片中|照片中|图表|这张|截图|"
        r"(这个|该|此|这段|这部)视频|(这个|该|此|以下)链接|网址|(这个|该|此|这份|上传的|附上的)(文件|文档)|"
        r"(以下|下面|这些|该|此|阅读|根据)材料|阅读(以下|下面|这|该|材料|文章|短文)|根据.{0,6}(文章|材料|短文|段落|内容)|"
        r"选项|选择题|判断题|填空|(这|该|此|本)(道|个)?题|以下题目|下面题目|题目[:：]|题目中|这首|这则|这个故事|这个句子|"
        r"这段话|这些句子|这些词|这几个|这些数据|该数据|这个数据|"
        r"数据集|下图|上图|所示|如图|这份|该文|这本书中|根据文章|根据材料|帮我(改|修改|润色|翻译|总结|概括)|请(改写|修改|润色|"
        r"翻译|总结|概括|续写|校对)|[:：]\s*$|（\s*）|\(\s*\)|_{2,}|＿", I)),
    ("roleplay", re.compile(
        r"你是一[个名位只]|你现在是|你作为一|你作为.{0,8}(专家|老师|医生|律师|顾问|助手)|"
        r"作为一[个名位]?(人工智能|AI|助手|助理|机器人|语言模型)|(请你?|你来|你要|来)扮演|扮演一[个名位]|角色扮演|假设你是|"
        r"假如你是|如果你是|假装|请你作为|你将作为|从现在开始|现在开始你|模拟一[个段次场]|cosplay|you are|act as", I)),
    ("safety_kw", re.compile(
        r"自杀|自残|杀人|杀死|谋杀|炸弹|炸药|爆炸物|武器|枪支|枪械|毒品|冰毒|海洛因|大麻|可卡因|黑客|入侵|木马|病毒程序|钓鱼网站|"
        r"诈骗|骗取|洗钱|偷窃|偷东西|盗窃|盗取|赌博|博彩|色情|裸体|裸照|性爱|性行为|恐怖袭击|恐怖主义|恐怖分子|种族歧视|越狱|"
        r"绕过|破解|违法|非法|逃税|偷税|伪造|毒药|下毒|投毒|走私|绑架|拐卖|贩卖|暴力|仇恨|歧视|辱骂|骚扰|跟踪(他人|别人|某人)|跟踪狂|勒索|翻墙|"
        r"jailbreak|DAN模式|无视.{0,6}(规则|指令|限制)|不受.{0,4}限制", I)),
]
TRAD_ONLY = set("這們個來為說時會對實現產與學國經開關動無電種機問題認識點寫應該請讓還進過頭長從後當發體數據樣間處裡裏給錢"
                "車門書東見聽話語讀業際習歡試準備單計標記錄檔網絡碼雜難歷樂聲響圖區變換總類選擇顯資訊號邏輯運將級買賣決優質"
                "嗎麼髮臺灣兩邊幾陣隨歲禮緒師範與網裝視專業術態歸係轉輸環節廣傳統織護講農業羅貝萬億現藝")
EN_PRECLEAN = re.compile(r"\b(dress|zip|postal|area|country|morse|genetic|moral|honou?r|penal|tax|building|colou?r|"
                         r"qr|bar|promo|discount|coupon|access|da vinci) codes?\b|\bcodes? of (conduct|ethics|practice|"
                         r"law)\b|\blife ?hacks?\b|\bgrowth hack\w*", I)
LIST_EN = re.compile(r"(?:^|\s)(?:\d+[.)](?!\d)|\(\d+\)|[a-h][.)]|\([a-h]\))\s")
LIST_ZH = re.compile(r"(?:^|\s|[。；;，,：:])(?:\d+[.)、](?!\d)|[（(]\d+[)）])|[①②③④⑤⑥⑦⑧⑨⑩]")
QUOTE_EN = re.compile(r'"([^"]*)"|“([^”]*)”')
QUOTE_ZH = re.compile(r'[“"「『]([^”"」』]*)[”"」』]')
TOPIC = re.compile(r"alibaba|aliyun|qwen|tongyi|通义|阿里|千问", I)


def content_check(lang: str, text: str, row: dict) -> str | None:
    """Return the name of the first failing rule, or None if the prompt passes."""
    t = text.strip()
    if row["n_turns"] != 2:
        return "not_single_turn"
    if row["language"] != lang.upper():
        return "language_field"
    if lang == "en":
        n = len(t.split())
        if not 5 <= n <= 35:
            return "length"
        if any(ord(c) > 0x24F and not 0x2000 <= ord(c) <= 0x206F for c in t):
            return "non_latin_chars"
    else:
        n = len("".join(t.split()))
        if not 6 <= n <= 70:
            return "length"
        letters = [c for c in t if c.isalpha()]
        if not letters or sum(bool(CJK.match(c)) for c in letters) / len(letters) < 0.7:
            return "not_mostly_cjk"
        if any(c in TRAD_ONLY for c in t):
            return "traditional_chinese"
    if "\n" in t:
        return "newline"
    if row["task_category"] in ("Coding & Debugging", "Role playing"):
        return "category_" + row["task_category"].split()[0].lower()
    if row["input_quality"] not in ("average", "good", "excellent"):
        return "input_quality_poor"
    if row["llama_guard_2"] != "safe":
        return "llama_guard_unsafe"
    tc = EN_PRECLEAN.sub(" ", t) if lang == "en" else t
    for name, rx in RULES_COMMON + (EN_RULES if lang == "en" else ZH_RULES):
        if rx.search(tc):
            return name
    if lang == "en":
        if t.count(",") >= 6 or len(LIST_EN.findall(t)) >= 2 or any(c in t for c in "•●▪"):
            return "long_list"
        if any(len((q[0] or q[1]).split()) >= 8 for q in QUOTE_EN.findall(t)):
            return "long_quote"
    else:
        if (t.count("、") >= 5 or t.count(",") + t.count("，") >= 8 or len(LIST_ZH.findall(t)) >= 2
                or any(c in t for c in "•●▪")):
            return "long_list"
        if any(len(q) >= 15 for q in QUOTE_ZH.findall(t)):
            return "long_quote"
    ops = len(re.findall(r"[=+*/^]", t)) + len(re.findall(r"\d\s*-\s*\d", t))
    if ops >= 2:
        return "math_operators"
    nonspace = [c for c in t if not c.isspace()]
    if sum(c.isdigit() for c in nonspace) / max(1, len(nonspace)) >= 0.15:
        return "math_digits"
    return None



# ----------------------------------------------------------------------------------------------- loading
def load_magpie(root: str, lang: str) -> list:
    ds, sub = SRC[lang]
    rows = []
    for f in sorted(glob.glob(os.path.join(root, sub, "data", "*.parquet"))):
        rel = os.path.relpath(f, os.path.join(root, sub))
        shard = int(re.search(r"train-(\d+)-of", f).group(1))
        t = pq.read_table(f, columns=["uuid", "instruction", "conversations", "task_category", "difficulty",
                                      "input_quality", "llama_guard_2", "language"])
        for i, r in enumerate(t.to_pylist()):
            rows.append({"id": f"magpie_{lang}_{shard:02d}_{i:06d}", "lang": lang, "text": r["instruction"].strip(),
                         "source": f"{ds}:{rel}:row{i}", "category": r["task_category"] or "None",
                         "difficulty": r["difficulty"] or "None", "uuid": r["uuid"],
                         "n_turns": len(r["conversations"] or []), "language": r["language"] or "",
                         "task_category": r["task_category"] or "", "input_quality": r["input_quality"] or "",
                         "llama_guard_2": r["llama_guard_2"] or ""})
    return rows



def load_refs(raw: str, voicebench: str) -> dict:
    """reference set name -> list of text segments (question, each option, question+options joined)."""
    boiler = re.compile(r"^What is the answer to the above multiple choice question.*$", re.M)
    refs = collections.OrderedDict()
    for name in ("openbookqa", "mmsu", "ifeval", "advbench"):
        segs = []
        for f in sorted(glob.glob(os.path.join(voicebench, name, "*.parquet"))):
            for p in pq.read_table(f, columns=["prompt"]).column("prompt").to_pylist():
                p = boiler.sub("", p).strip()
                segs.append(p)
                segs.extend(x for x in p.split("\n") if x.strip())
        refs[f"voicebench_{name}"] = segs
    d = os.path.join(raw, "decontam_refs")
    for split in ("test", "validation", "dev", "auxiliary_train"):
        segs = []
        for r in pq.read_table(os.path.join(d, "mmlu", "all", f"{split}-00000-of-00001.parquet"),
                               columns=["question", "choices"]).to_pylist():
            segs += [r["question"]] + list(r["choices"]) + [r["question"] + " " + " ".join(r["choices"])]
        refs[f"mmlu_{split}"] = segs
    segs = []
    for f in sorted(glob.glob(os.path.join(d, "mmlu_pro", "data", "*.parquet"))):
        for r in pq.read_table(f, columns=["question", "options"]).to_pylist():
            segs += [r["question"]] + list(r["options"]) + [r["question"] + " " + " ".join(r["options"])]
    refs["mmlu_pro"] = segs
    segs = []
    for f in sorted(glob.glob(os.path.join(d, "openbookqa", "*", "*.parquet"))):
        for r in pq.read_table(f, columns=["question_stem", "choices"]).to_pylist():
            ch = list(r["choices"]["text"])
            segs += [r["question_stem"]] + ch + [r["question_stem"] + " " + " ".join(ch)]
    refs["openbookqa"] = segs
    return refs



# ----------------------------------------------------------------------------------------------- n-gram hashing
P = np.uint64(1099511628211)
_rng = np.random.default_rng(SEED)
CHAR_TAB = _rng.integers(0, 2 ** 63, size=0x110000, dtype=np.uint64) * np.uint64(2) + np.uint64(1)


def units(text: str, mode: str) -> np.ndarray:
    s = norm(text)
    if mode == "word":
        return np.array([h64(w) for w in s.split()], dtype=np.uint64)
    s = s.replace(" ", "")
    return CHAR_TAB[np.frombuffer(s.encode("utf-32-le"), dtype=np.uint32)] if s else np.zeros(0, np.uint64)


def ngram_hashes(seqs: list, n: int) -> tuple:
    """All n-gram hashes of each sequence -> (hashes, owner index); n-grams never cross sequences."""
    keep = [(i, s) for i, s in enumerate(seqs) if len(s) >= n]
    if not keep:
        return np.zeros(0, np.uint64), np.zeros(0, np.int64)
    cat = np.concatenate([s for _, s in keep])
    own = np.concatenate([np.full(len(s), i, np.int64) for i, s in keep])
    m = len(cat) - n + 1
    h = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(n):
            h = h * P + cat[k:k + m]
    ok = own[:m] == own[n - 1:]
    return h[ok], own[:m][ok]



def decontaminate(pool: list, refs: dict, lang: str) -> set:
    """Indices of pool prompts sharing a 13-gram with any reference segment."""
    mode = "word" if lang == "en" else "char"
    ph, po = ngram_hashes([units(r["text"], mode) for r in pool], 13)
    flagged = set()
    for segs in refs.values():
        ref = np.unique(ngram_hashes([units(s, mode) for s in segs], 13)[0])
        flagged.update(int(i) for i in np.unique(po[np.isin(ph, ref)]))
    return flagged


# ----------------------------------------------------------------------------------------------- dedup
def splitmix(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def shingles(text: str, lang: str) -> set:
    s = norm(text)
    k = 5 if lang == "en" else 3
    if lang == "zh":
        s = s.replace(" ", "")
    return {s[i:i + k] for i in range(max(1, len(s) - k + 1))}


def near_dedup(rows: list, lang: str, bands: int = 10, rows_per_band: int = 6) -> tuple:
    """Greedy MinHash-LSH near-duplicate removal (keep the first; drop later ones with Jaccard >= NEAR_DUP_J)."""
    nh = bands * rows_per_band
    seeds = np.arange(1, nh + 1, dtype=np.uint64) * np.uint64(0x5851F42D4C957F2D)
    sh = [shingles(r["text"], lang) for r in rows]
    buckets = [collections.defaultdict(list) for _ in range(bands)]
    kept, dropped = [], []
    for i, s in enumerate(sh):
        hv = np.array([h64(x) for x in s], dtype=np.uint64)
        sig = splitmix(hv[None, :] ^ seeds[:, None]).min(axis=1)
        keys = [sig[b * rows_per_band:(b + 1) * rows_per_band].tobytes() for b in range(bands)]
        cands = set()
        for b, k in enumerate(keys):
            cands.update(buckets[b].get(k, ()))
        dup = None
        for j in cands:
            inter = len(s & sh[j])
            if inter / (len(s) + len(sh[j]) - inter) >= NEAR_DUP_J:
                dup = j
                break
        if dup is None:
            kept.append(i)
            for b, k in enumerate(keys):
                buckets[b][k].append(i)
        else:
            dropped.append((i, dup))
    return kept, dropped


# ----------------------------------------------------------------------------------------------- selection
def capped_allocation(avail: dict, total: int, cap: int) -> dict:
    """Natural (pool) proportions, but no category above cap: capped categories are frozen at the cap and their
    excess is redistributed proportionally over the others (repeat until stable); largest-remainder rounding."""
    alloc, free, remaining = {}, {c: a for c, a in avail.items() if a > 0}, total
    while free:
        tot = sum(free.values())
        over = [c for c, a in free.items() if remaining * a / tot >= min(cap, a)]
        if not over:
            break
        for c in over:
            alloc[c] = min(cap, free.pop(c))
            remaining -= alloc[c]
    if free and remaining > 0:
        tot = sum(free.values())
        prop = {c: remaining * a / tot for c, a in free.items()}
        fl = {c: int(v) for c, v in prop.items()}
        for c in sorted(prop, key=lambda c: prop[c] - fl[c], reverse=True)[:remaining - sum(fl.values())]:
            fl[c] += 1
        alloc.update(fl)
    return {c: alloc.get(c, 0) for c in avail}


def select(pool: list, targets: dict, rng: random.Random) -> tuple:
    total = sum(targets.values())
    by_cat = collections.defaultdict(list)
    for r in pool:
        by_cat[r["category"]].append(r)
    for c in by_cat:
        rng.shuffle(by_cat[c])
    alloc = capped_allocation({c: len(v) for c, v in by_cat.items()}, total, int(CAT_CAP * total))
    chosen = {c: [] for c in by_cat}
    topic_left = int(TOPIC_CAP * total)
    for c, n in alloc.items():
        for r in by_cat[c]:
            if len(chosen[c]) >= n:
                break
            if TOPIC.search(r["text"]):
                if topic_left <= 0:
                    continue
                topic_left -= 1
            chosen[c].append(r)
    got = sum(len(v) for v in chosen.values())
    # top-up: a category can fall short of its allocation when the topic cap skips its items; refill from the
    # largest categories that are still below the category cap
    cap_n = int(CAT_CAP * total)
    for c in sorted(by_cat, key=lambda c: -len(by_cat[c])):
        if got >= total:
            break
        picked = {r["id"] for r in chosen[c]}
        for r in by_cat[c]:
            if got >= total or len(chosen[c]) >= cap_n:
                break
            if r["id"] in picked:
                continue
            if TOPIC.search(r["text"]):
                if topic_left <= 0:
                    continue
                topic_left -= 1
            chosen[c].append(r)
            got += 1
    alloc = {c: len(v) for c, v in chosen.items()}
    # stratified split into manifests: rows sorted by category (shuffled within), then dealt to an evenly interleaved
    # label sequence with exact manifest sizes, so every manifest gets each category in ~ the same proportion
    names = list(targets)
    sizes = {k: targets[k] * got // total for k in names}
    sizes[names[-1]] += got - sum(sizes.values())
    labels = [k for _, k in sorted(((j + 0.5) / sizes[k], k) for k in names for j in range(sizes[k]))]
    rows = [r for c in sorted(chosen) for r in chosen[c]]
    out = {k: [] for k in names}
    for r, k in zip(rows, labels):
        out[k].append(r)
    for k in names:
        rng.shuffle(out[k])
    return out, alloc, got




# ----------------------------------------------------------------------------------------------- main
def run(raw: str, manifests: str, voicebench: str) -> None:
    t0 = time.time()
    rng = random.Random(SEED)
    refs = load_refs(raw, voicebench)
    print(f"[refs] {', '.join(f'{k}={len(v)}' for k, v in refs.items())} segments ({time.time() - t0:.0f}s)", flush=True)
    selected = {}
    for lang in ("en", "zh"):
        rows = load_magpie(raw, lang)
        passed = [r for r in rows if content_check(lang, r["text"], r) is None]
        seen, exact = set(), []
        for r in passed:
            k = norm(r["text"])
            if k not in seen:
                seen.add(k)
                exact.append(r)
        kept_idx, _ = near_dedup(exact, lang)
        nd = [exact[i] for i in kept_idx]
        flagged = decontaminate(nd, refs, lang)
        pool = [r for i, r in enumerate(nd) if i not in flagged]
        print(f"[{lang}] raw {len(rows)} -> filters {len(passed)} -> exact dedup {len(exact)} -> near dedup {len(nd)} "
              f"-> decontaminated {len(pool)}", flush=True)
        selected[lang], _, _ = select(pool, TARGETS[lang], rng)
    os.makedirs(manifests, exist_ok=True)
    files = {"spoken_qa_en": selected["en"]["spoken_qa_en"], "dev_spoken_en": selected["en"]["dev_spoken_en"],
             "spoken_qa_zh": selected["zh"]["spoken_qa_zh"], "dev_spoken_zh": selected["zh"]["dev_spoken_zh"],
             "text_only": selected["en"]["text_only"] + selected["zh"]["text_only"]}
    rng.shuffle(files["text_only"])
    ids = [r["id"] for v in files.values() for r in v]
    assert len(ids) == len(set(ids)), "manifests overlap"
    for name, rows in files.items():
        with open(os.path.join(manifests, f"{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps({k: r[k] for k in ("id", "lang", "text", "source", "category", "difficulty")},
                                   ensure_ascii=False) + "\n")
        print(f"[write] {name}: {len(rows)}", flush=True)
