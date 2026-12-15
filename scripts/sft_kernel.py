#!/usr/bin/env python3
"""ZLAIM SFT kernel v2 (speed) — Kaggle T4x2, self-contained.

WHY v1 WAS SLOW (evidence: 395 steps, 28264s, 0.16 epoch, peak 7.59GB):
71s/optimizer-step = 8.9s/sample at batch1xaccum8. Root causes, in order:
1. bf16 on T4: Turing (sm75) has NO bf16 tensor cores -> bf16 matmuls fall
   back to a slow path. T4 fp16 tensor peak is 65 TFLOPS; v1 effective
   throughput was ~0.1-0.3 TFLOPS. FIX: fp16 autocast + fp32 master weights.
2. Single GPU: plain `python script.py` = HF Trainer on 1 card, second T4
   idle. FIX: self-relaunch under torchrun DDP when 2 GPUs visible.
3. per_device_batch=1 + grad_accum=8: tiny kernels, launch-bound.
   FIX: batch 8/GPU x2 GPU, accum 1 (eff. batch 16, same as v1 intent),
   length-grouped batches + dynamic padding (no pad-to-1024 waste).
4. gradient_checkpointing on despite 7.59GB peak of 16GB: +~33% recompute
   for nothing. FIX: off; memory math below fits.
5. seq 1024 fixed truncation. FIX: 512 default (chat SFT median << 512;
   longer rows truncated, count logged). ZLAIM_SEQ_LEN to raise.
6. Tokenization single-threaded in Dataset.__init__. FIX: datasets.map
   num_proc=4 pre-tokenize + cache.

MEMORY MATH (per T4, 16GB), full-param, fp32 master + fp16 autocast:
  0.8B: weights fp32 3.2 + grads fp32 3.2 + AdamW-8bit states 1.6
        + activations (batch8 x seq512, sdpa, no ckpt) ~3-4
        + autocast fp16 weight copies ~1.6  => ~13-14GB. Fits.
  0.6B: 2.4 + 2.4 + 1.2 + ~3 + 1.2 => ~10GB. Fits easily.
  Fallback if bitsandbytes missing: adamw_torch_fused (Adam fp32 states
  6.4GB @0.8B) + gradient_checkpointing auto-on. OOM -> LoRA r16 (as v1).
  Flash-attn NOT used: requires sm80+, T4 is sm75. sdpa (mem-efficient
  backend supports fp16 on Turing) is the right choice here.
  Packing NOT used: sdpa has no varlen/position_ids segmentation (that's
  FA2), packed samples would cross-attend. Length-grouped dynamic padding
  recovers most of the waste without contamination.

THROUGHPUT ESTIMATE (0.8B integrated, 72k rows x 2 epochs):
  Assume avg 350 tok/row (log actual in evidence): 50M tokens total.
  FLOPs ~= 6*N*T = 6*0.8e9*50e6 = 2.4e17.
  2x T4 fp16 peak 130 TFLOPS; realistic MFU 25-35% -> 32-45 TFLOPS
  -> 1.5-2.1h pure Transformer. Qwen3.5 DeltaNet reference kernels:
  budget 1.5-2x slowdown -> ~3-4.5h. Inside one 8h kernel with margin.
  vs v1 pace (3160 samples/7.85h) this is a ~30-60x sample-throughput gain;
  claim only the conservative end until evidence lands.
  Tokens/step: eff.batch16 x ~350 avg = ~5600 tok/step (padded ~6500);
  steps = 72000*2/16 = 9000; target <=1.8s/step avg -> <=4.5h.

THINK-LEAK FIX: Qwen3 chat template can emit an empty
"<think>\n\n</think>\n\n" assistant prefix; training on it teaches the model
to open every reply with it. Here: (a) strip <think>...</think> blocks from
assistant content in data, (b) install a no-think chat template (assistant
turn = header + content + <|im_end|>) so train/inference format has no
think scaffold at all. Evidence logs rows stripped.

Honest label unchanged: fine-tune of an open base, not from-scratch ZLAIM.
"""
import glob, json, os, re, subprocess, sys, time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
START = time.time()
CONFIG = {
    "base": os.environ.get("ZLAIM_BASE", "Qwen/Qwen3-0.6B"),
    "epochs": float(os.environ.get("ZLAIM_EPOCHS", "2")),
    "lr": float(os.environ.get("ZLAIM_LR", "1e-5")),
    "seq_len": int(os.environ.get("ZLAIM_SEQ_LEN", "512")),
    "batch": int(os.environ.get("ZLAIM_BATCH", "8")),          # per GPU
    "grad_accum": int(os.environ.get("ZLAIM_GRAD_ACCUM", "1")),
    "max_hours": float(os.environ.get("ZLAIM_MAX_HOURS", "8")),
    "out": os.environ.get("ZLAIM_OUT", "/kaggle/working/zlaim-chat-0.6b-v1"),
    "evidence": os.environ.get("ZLAIM_EVIDENCE", "/kaggle/working/evidence_sft.json"),
    "hf_datasets": [s for s in os.environ.get("ZLAIM_HF_DATASETS", "").split(",") if s],
    "freeze_vision": os.environ.get("ZLAIM_FREEZE_VISION", "1") == "1",
}

NO_THINK_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

def clean_rows(rows):
    """Strip think blocks from assistant turns; drop rows left empty."""
    stripped, out = 0, []
    for r in rows:
        msgs = []
        for m in r["messages"]:
            c = m["content"]
            if m["role"] == "assistant" and "<think>" in c:
                c2 = THINK_RE.sub("", c).strip()
                if c2 != c:
                    stripped += 1
                c = c2
            msgs.append({"role": m["role"], "content": c})
        if msgs and msgs[-1]["role"] == "assistant" and msgs[-1]["content"]:
            out.append({"messages": msgs})
    return out, stripped

def pip_install():
    pkgs = ["transformers>=4.51,<5", "accelerate>=1.0", "peft>=0.15",
            "datasets>=3.0", "bitsandbytes>=0.44"]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])

def maybe_relaunch_ddp():
    """Relaunch under torchrun if >1 GPU and not already distributed."""
    if os.environ.get("WORLD_SIZE") or os.environ.get("ZLAIM_NO_DDP"):
        return
    try:
        import torch
        n = torch.cuda.device_count()
    except Exception:
        return
    if n > 1:
        print(f"relaunching DDP on {n} GPUs")
        env = dict(os.environ, ZLAIM_DDP_CHILD="1")
        r = subprocess.run([sys.executable, "-m", "torch.distributed.run",
                            f"--nproc_per_node={n}", "--master_port=29511",
                            os.path.abspath(__file__)], env=env)
        sys.exit(r.returncode)

def find_data():
    rows, files = [], []
    for path in sorted(glob.glob("/kaggle/input/**/*.jsonl", recursive=True)):
        try:
            got = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        except Exception as e:
            print(f"skip {path}: {e}"); continue
        got = [r for r in got if isinstance(r, dict) and r.get("messages")]
        if got:
            files.append({"path": path, "rows": len(got)}); rows += got
    if CONFIG["hf_datasets"]:
        from datasets import load_dataset
        for ds_id in CONFIG["hf_datasets"]:
            ds = load_dataset(ds_id, split="train")
            got = [r for r in ds if r.get("messages")]
            files.append({"path": f"hf:{ds_id}", "rows": len(got)}); rows += got
    if not rows:
        tree = "\n".join(sorted(glob.glob("/kaggle/input/**/*", recursive=True))[:200])
        raise SystemExit("no SFT jsonl with messages found under /kaggle/input:\n" + tree)
    seen, uniq = set(), []
    for r in rows:
        key = json.dumps(r["messages"][-2:], ensure_ascii=False)
        if key not in seen:
            seen.add(key); uniq.append(r)
    uniq, stripped = clean_rows(uniq)
    print(f"data: {len(rows)} rows -> {len(uniq)} deduped/cleaned, "
          f"think-stripped msgs={stripped}, files={files}")
    return uniq, files, stripped

def build_dataset(rows, tok):
    """Pre-tokenize in parallel; assistant-only labels; length column for
    group_by_length. Returns (dataset, collate, stats)."""
    import torch
    from datasets import Dataset
    seq = CONFIG["seq_len"]
    def encode(batch):
        out = {"input_ids": [], "labels": [], "length": []}
        for msgs in batch["messages"]:
            prompt = tok.apply_chat_template(msgs[:-1], tokenize=False,
                                             add_generation_prompt=True)
            full = tok.apply_chat_template(msgs, tokenize=False)
            p = tok(prompt, add_special_tokens=False)["input_ids"]
            f = tok(full, add_special_tokens=False)["input_ids"][:seq]
            if len(f) <= len(p):
                continue
            out["input_ids"].append(f)
            out["labels"].append([-100] * len(p) + f[len(p):])
            out["length"].append(len(f))
        return out
    ds = Dataset.from_list([{"messages": r["messages"]} for r in rows])
    ds = ds.map(encode, batched=True, batch_size=256, num_proc=4,
                remove_columns=["messages"], desc="tokenize")
    lens = ds["length"]
    stats = {"rows_trained": len(ds), "tokens_total": int(sum(lens)),
             "len_mean": round(sum(lens) / max(1, len(lens)), 1),
             "len_max": max(lens) if lens else 0,
             "rows_truncated_at_seq": sum(1 for l in lens if l >= seq)}
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ii, ll, am = [], [], []
        for b in batch:
            k = len(b["input_ids"])
            ii.append(b["input_ids"] + [pad] * (n - k))
            ll.append(b["labels"] + [-100] * (n - k))
            am.append([1] * k + [0] * (n - k))
        return {"input_ids": torch.tensor(ii), "labels": torch.tensor(ll),
                "attention_mask": torch.tensor(am)}
    return ds, collate, stats

def load_model(mode):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CONFIG["base"])
    tok.chat_template = NO_THINK_TEMPLATE  # no think scaffold, train==infer
    # fp32 master weights + fp16 autocast (T4 has fp16, not bf16, tensor cores)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            CONFIG["base"], torch_dtype=torch.float32, attn_implementation="sdpa")
    except Exception as e:  # multimodal base (Qwen3.5-0.8B): image-text class
        print("AutoModelForCausalLM failed, trying ImageTextToText:", e)
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            CONFIG["base"], torch_dtype=torch.float32, attn_implementation="sdpa")
    if CONFIG["freeze_vision"]:
        frozen = 0
        for name, p in model.named_parameters():
            if any(k in name for k in ("vision", "visual", "image")):
                p.requires_grad = False; frozen += p.numel()
        if frozen:
            print(f"froze vision params: {frozen/1e6:.0f}M")
    model.config.use_cache = False
    if mode == "lora":
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"]))
        model.print_trainable_parameters()
    return model, tok

def train(mode, rows):
    import torch
    from transformers import Trainer, TrainingArguments, TrainerCallback
    model, tok = load_model(mode)
    ds, collate, stats = build_dataset(rows, tok)
    print("dataset stats:", stats)
    try:
        import bitsandbytes  # noqa
        optim, grad_ckpt = "adamw_bnb_8bit", False
    except Exception:
        optim, grad_ckpt = "adamw_torch_fused", True
        print("bitsandbytes unavailable: fused AdamW + grad ckpt fallback")
    deadline = START + CONFIG["max_hours"] * 3600
    class Deadline(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if time.time() > deadline - 600:
                control.should_training_stop = True
    world = int(os.environ.get("WORLD_SIZE", "1"))
    eff_batch = CONFIG["batch"] * CONFIG["grad_accum"] * world
    args = TrainingArguments(
        output_dir=CONFIG["out"] + "-ckpt", num_train_epochs=CONFIG["epochs"],
        per_device_train_batch_size=CONFIG["batch"],
        gradient_accumulation_steps=CONFIG["grad_accum"],
        learning_rate=CONFIG["lr"] if mode == "full" else 1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=max(10, int(len(ds) * CONFIG["epochs"] / eff_batch * 0.03)),
        fp16=True, bf16=False,  # T4: fp16 tensor cores, no bf16
        logging_steps=20, save_strategy="epoch", report_to=[],
        gradient_checkpointing=grad_ckpt, optim=optim,
        group_by_length=True, length_column_name="length",
        dataloader_num_workers=4, dataloader_pin_memory=True,
        ddp_find_unused_parameters=False, seed=42,
        save_only_model=True)
    trainer = Trainer(model=model, args=args, train_dataset=ds,
                      data_collator=collate, callbacks=[Deadline()])
    t0 = time.time()
    trainer.train()
    train_seconds = time.time() - t0
    if mode == "lora":
        model = model.merge_and_unload()
    model.config.use_cache = True
    if trainer.is_world_process_zero():
        model.to(torch.bfloat16).save_pretrained(CONFIG["out"])
        tok.save_pretrained(CONFIG["out"])
    hist = [{"step": h["step"], "loss": h["loss"]}
            for h in trainer.state.log_history if "loss" in h]
    steps = trainer.state.global_step
    stats.update({"world_size": world, "eff_batch": eff_batch, "optim": optim,
                  "grad_ckpt": grad_ckpt, "train_seconds": round(train_seconds),
                  "sec_per_step": round(train_seconds / max(1, steps), 3),
                  "samples_per_sec": round(steps * eff_batch / max(1, train_seconds), 2),
                  "tokens_per_sec_est": round(
                      stats["tokens_total"] * CONFIG["epochs"] / max(1, train_seconds))})
    return hist, steps, stats

def main():
    maybe_relaunch_ddp()
    pip_install()
    import torch
    rank = int(os.environ.get("RANK", "0"))
    print("cuda:", torch.cuda.is_available(),
          [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
          "rank", rank)
    rows, files, stripped = find_data()
    mode = "full"
    try:
        hist, steps, stats = train("full", rows)
    except torch.cuda.OutOfMemoryError as e:
        print("full-param OOM, falling back to LoRA:", e)
        torch.cuda.empty_cache(); mode = "lora"
        hist, steps, stats = train("lora", rows)
    if rank != 0:
        return
    ev = {"base": CONFIG["base"], "mode": mode, "epochs": CONFIG["epochs"],
          "seq_len": CONFIG["seq_len"], "precision": "fp16-autocast/fp32-master",
          "data_files": files, "rows": len(rows), "think_stripped_msgs": stripped,
          "steps": steps, "loss_curve": hist,
          "loss_first": hist[0]["loss"] if hist else None,
          "loss_last": hist[-1]["loss"] if hist else None,
          "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
          "wall_seconds": round(time.time() - START),
          "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
          "out": CONFIG["out"], "stats": stats,
          "honest_label": "fine-tune of open base, not from-scratch ZLAIM"}
    json.dump(ev, open(CONFIG["evidence"], "w"), ensure_ascii=False, indent=2)
    print(json.dumps(ev, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
