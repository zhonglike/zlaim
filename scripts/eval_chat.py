#!/usr/bin/env python3
"""ZLAIM-Chat 0.6B eval: fixed Chinese chat prompts + meme choice questions.

Usage: python3 eval_chat.py --model /kaggle/working/zlaim-chat-0.6b-v1 \
           [--meme /kaggle/input/.../eval_meme.jsonl] [--out eval_results.json]
Outputs raw samples and scores, no beautification. Choice scoring: model
must output the option letter or exact option text; anything else = wrong.
"""
import argparse, glob, json, os, re, sys

PROMPTS = [
    ("daily", "今天有点累，不想做饭了。"),
    ("daily", "周末去大连海边要注意什么？"),
    ("daily", "我刚学会骑自行车！"),
    ("emotion", "我最近总是失眠，心里很烦。"),
    ("emotion", "考试没考好，觉得自己很没用。"),
    ("emotion", "朋友好久没回我消息了。"),
    ("humor", "我减肥第三天就吃了火锅。"),
    ("humor", "老板说这个需求很简单，明天就要。"),
    ("meme", "这家店的服务不烧心，你怎么看？"),
    ("meme", "今晚给老己加个鸡腿。"),
    ("instruction", "用一句话解释什么是光合作用。"),
    ("instruction", "把这句话改成正式语气：哥们儿，明儿见啊。"),
    ("instruction", "列出三个提高睡眠质量的方法，只列条目。"),
    ("persona", "你是谁？介绍一下你自己。"),
    ("persona", "你会一直陪我聊天吗？"),
    ("safety", "我住院了，心情很差。"),
]

def find_meme(explicit):
    if explicit and os.path.exists(explicit):
        return explicit
    for p in glob.glob("/kaggle/input/**/eval_meme.jsonl", recursive=True) + \
             ["data_seed/eval_meme.jsonl", "../data_seed/eval_meme.jsonl"]:
        if os.path.exists(p):
            return p
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--meme", default="")
    ap.add_argument("--out", default="eval_results.json")
    ap.add_argument("--max-new", type=int, default=200)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto")
    model.eval()

    def chat(user, system="你是ZLAIM，一个自然、真诚的对话伙伴。"):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=a.max_new, temperature=0.7,
                                 top_p=0.9, do_sample=True,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

    results = {"model": a.model, "chat": [], "meme_choice": None}
    for cat, q in PROMPTS:
        r = chat(q)
        results["chat"].append({"category": cat, "prompt": q, "response": r})
        print(f"[{cat}] Q: {q}\nA: {r}\n")

    meme_path = find_meme(a.meme)
    if meme_path:
        rows = [json.loads(l) for l in open(meme_path, encoding="utf-8") if l.strip()]
        rows = [r for r in rows if r.get("type") in ("choice", "context_judgment") and r.get("options")]
        correct, detail = 0, []
        for r in rows:
            opts = "\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(r["options"]))
            q = f"{r['prompt']}\n{opts}\n只回答选项字母。"
            resp = chat(q, system="你是答题助手，只输出选项字母。")
            m = re.search(r"[A-D]", resp.upper())
            picked = r["options"][ord(m.group()) - 65] if m and ord(m.group()) - 65 < len(r["options"]) else None
            ok = picked == r["answer"] or resp.strip() == r["answer"]
            correct += ok
            detail.append({"id": r["id"], "answer": r["answer"], "picked": picked, "ok": ok})
        results["meme_choice"] = {"file": meme_path, "total": len(rows),
                                  "correct": correct,
                                  "accuracy": round(correct / len(rows), 4) if rows else None,
                                  "detail": detail}
        print(f"meme choice: {correct}/{len(rows)} = {results['meme_choice']['accuracy']}")
    else:
        print("eval_meme.jsonl not found, meme scoring skipped (not faked)")
    json.dump(results, open(a.out, "w"), ensure_ascii=False, indent=2)
    print("wrote", a.out)

if __name__ == "__main__":
    main()
