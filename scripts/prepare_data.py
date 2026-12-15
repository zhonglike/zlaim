#!/usr/bin/env python3
"""ZLAIM-Chat 0.6B SFT data prep. Runs inside a Kaggle kernel (internet on).

Streams license-clean datasets from HF, converts to chat messages, mixes
the in-house persona/meme seed (upsampled), dedups, splits train/val.
Selection rationale + license evidence: DATA_CHOICE.md.

Local check: python3 prepare_data.py --mock   (no downloads)
Kaggle:      python3 prepare_data.py --out /kaggle/working/chat06_data \
                 --seed /kaggle/input/zlaim-seed/sft_seed.jsonl
"""
import argparse, hashlib, json, os, random, re, sys
from collections import Counter

# (repo, quota, kind) -- quotas sum to ~55k before seed upsampling
SOURCES = [
    ("BAAI/COIG", 20000, "coig"),
    ("OpenAssistant/oasst2", 12000, "oasst2"),
    ("HuggingFaceTB/smol-smoltalk", 15000, "messages"),
    ("allenai/tulu-3-sft-mixture", 8000, "tulu"),
    ("Congliu/Chinese-DeepSeek-R1-Distill-data-110k-SFT", 5000, "r1"),
]
TULU_DENY = ("wildchat", "no_robots", "ultrafeedback", "nectar")
SEED_UPSAMPLE = 20
MAX_CHARS = 6000
THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def clean_messages(msgs):
    out = []
    for m in msgs:
        role, text = m.get("role"), (m.get("content") or "").strip()
        text = THINK_RE.sub("", text).strip()
        if role not in ("system", "user", "assistant") or not text:
            return None
        out.append({"role": role, "content": text})
    if not any(m["role"] == "assistant" for m in out):
        return None
    if sum(len(m["content"]) for m in out) > MAX_CHARS:
        return None
    return out


def conv_coig(row):
    # COIG human_value/counterfactual rows vary; handle common shapes.
    if "conversations" in row:
        msgs = [{"role": "user" if c.get("from") in ("human", "user") else "assistant",
                 "content": c.get("value", "")} for c in row["conversations"]]
    elif "instruction" in row:
        msgs = [{"role": "user", "content": row["instruction"]},
                {"role": "assistant", "content": row.get("output", "")}]
    else:
        return None
    return clean_messages(msgs)


def conv_messages(row):
    return clean_messages(row.get("messages") or [])


def conv_tulu(row):
    src = (row.get("source") or "").lower()
    if any(d in src for d in TULU_DENY):
        return None
    return clean_messages(row.get("messages") or [])


def conv_r1(row):
    if "messages" in row:
        return clean_messages(row["messages"])
    q = row.get("instruction") or row.get("question") or ""
    a = row.get("output") or row.get("response") or ""
    return clean_messages([{"role": "user", "content": q},
                            {"role": "assistant", "content": a}])


CONVERTERS = {"coig": conv_coig, "messages": conv_messages,
              "tulu": conv_tulu, "r1": conv_r1, "oasst2": None}


def oasst2_paths(rows, quota, rng):
    """Flatten message trees to best-rank root->leaf paths (zh first)."""
    by_id = {r["message_id"]: r for r in rows}
    children = {}
    for r in rows:
        children.setdefault(r.get("parent_id"), []).append(r)
    paths = []
    for r in rows:
        if r.get("parent_id") is None and r.get("role") == "prompter":
            path, node = [], r
            while node is not None:
                path.append({"role": "user" if node["role"] == "prompter" else "assistant",
                             "content": node.get("text", "")})
                kids = [k for k in children.get(node["message_id"], [])
                        if not k.get("deleted") and k.get("review_result", True)]
                kids.sort(key=lambda k: k.get("rank") if k.get("rank") is not None else 99)
                node = kids[0] if kids else None
            msgs = clean_messages(path)
            if msgs:
                zh = any("\u4e00" <= ch <= "\u9fff" for m in msgs for ch in m["content"][:50])
                paths.append((0 if zh else 1, msgs))
    paths.sort(key=lambda p: p[0])
    return [m for _, m in paths[:quota]]


def stream_source(repo, quota, kind, rng):
    from datasets import load_dataset
    if kind == "oasst2":
        ds = load_dataset(repo, split="train")
        return oasst2_paths(list(ds), quota, rng)
    if kind == "coig":
        # file-level subsets only: human_value + counterfactual (see DATA_CHOICE)
        from huggingface_hub import hf_hub_download
        rows = []
        for fn in ("human_value_alignment_instructions_part1.json",
                   "human_value_alignment_instructions_part2.json"):
            with open(hf_hub_download(repo, fn, repo_type="dataset")) as f:
                text = f.read()
            try:
                data = json.loads(text)
                rows.extend(data if isinstance(data, list) else [data])
            except json.JSONDecodeError:  # JSONL
                rows.extend(json.loads(l) for l in text.splitlines() if l.strip())
        rng.shuffle(rows)
        out = []
        for r in rows:
            m = conv_coig(r)
            if m:
                out.append(m)
            if len(out) >= quota:
                break
        return out
    ds = load_dataset(repo, split="train", streaming=True)
    conv, out = CONVERTERS[kind], []
    for row in ds:
        m = conv(row)
        if m:
            out.append(m)
        if len(out) >= quota:
            break
    return out


def dedup(items):
    seen, out = set(), []
    for src, msgs in items:
        key = hashlib.sha256(json.dumps(msgs, ensure_ascii=False).encode()).hexdigest()
        if key not in seen:
            seen.add(key)
            out.append((src, msgs))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="chat06_data")
    ap.add_argument("--seed", default="../data_seed/sft_seed.jsonl")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--val-frac", type=float, default=0.02)
    a = ap.parse_args()
    rng = random.Random(42)
    items = []
    if a.mock:
        fake = {
            "coig": [{"instruction": "你好", "output": "你好呀，今天过得怎么样？"}],
            "messages": [{"messages": [{"role": "user", "content": "hi"},
                                        {"role": "assistant", "content": "hello!"}]}],
            "tulu": [{"source": "ai2-adapt-dev/wildchat_x",
                      "messages": [{"role": "user", "content": "x"},
                                   {"role": "assistant", "content": "y"}]},
                     {"source": "ai2-adapt-dev/flan_v2_converted",
                      "messages": [{"role": "user", "content": "2+2?"},
                                   {"role": "assistant", "content": "4"}]}],
            "r1": [{"instruction": "为什么天是蓝的？",
                    "output": "<think>散射</think>因为瑞利散射。"}],
        }
        for repo, quota, kind in SOURCES:
            if kind == "oasst2":
                rows = [
                    {"message_id": "1", "parent_id": None, "role": "prompter",
                     "text": "讲个笑话", "rank": None, "deleted": False, "review_result": True},
                    {"message_id": "2", "parent_id": "1", "role": "assistant",
                     "text": "为什么程序员分不清万圣节和圣诞节？因为 Oct 31 == Dec 25。",
                     "rank": 0, "deleted": False, "review_result": True},
                ]
                got = oasst2_paths(rows, quota, rng)
            else:
                got = [m for m in (CONVERTERS[kind](r) for r in fake[kind]) if m]
            items += [(repo, m) for m in got]
            print(f"mock {repo}: {len(got)}")
    else:
        for repo, quota, kind in SOURCES:
            try:
                got = stream_source(repo, quota, kind, rng)
            except Exception as e:  # one source failing must not kill the mix
                print(f"{repo}: FAILED {type(e).__name__}: {e}", flush=True)
                got = []
            items += [(repo, m) for m in got]
            print(f"{repo}: {len(got)}", flush=True)
    # in-house persona/meme seed, upsampled
    seed_items = []
    if os.path.exists(a.seed):
        with open(a.seed) as f:
            for line in f:
                row = json.loads(line)
                m = clean_messages(row.get("messages") or [])
                if m:
                    seed_items.append(("zlaim_seed", m))
    print(f"seed: {len(seed_items)} x{SEED_UPSAMPLE}")
    items = dedup(items)
    items += seed_items * SEED_UPSAMPLE
    rng.shuffle(items)
    n_val = max(1, int(len(items) * a.val_frac)) if not a.mock else 1
    val, train = items[:n_val], items[n_val:]
    os.makedirs(a.out, exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
            for src, msgs in part:
                f.write(json.dumps({"source": src, "messages": msgs},
                                   ensure_ascii=False) + "\n")
    stats = {"train": len(train), "val": len(val),
             "by_source": dict(Counter(s for s, _ in items))}
    with open(os.path.join(a.out, "stats.json"), "w") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
