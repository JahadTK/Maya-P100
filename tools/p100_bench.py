#!/usr/bin/env python3
"""p100_bench.py - PR #952's server test set (KaneQuah's table) against a running Maya server's OpenAI API.

Rows (temperature 0.7, thinking off, the model's end tokens banned so every answer writes its whole max_tokens):
  1. decode, one conversation, 400-token answers (tok/s; run twice, the second reported)
  2. decode, four conversations at once, total tok/s (run as a pair, the second reported)
  3. decode, three 5K-token conversations at once, total tok/s
  4. a 2.7K-token prompt, time to first token
  5. a 2.4K-token prompt after other work, time to first token
  6. a 210-token follow-up turn (on row 4's conversation), time to first token
  7. a 5.7K-token prompt arriving beside a running answer: that answer's longest gap between tokens, and the
     5.7K prompt's own time to first token

A "total" decode rate is the tokens all streams wrote inside the window in which every one of them was decoding
(from the last stream's first token to the first stream's last token), over that window.

Prompts are slices of real text (--corpus: a folder of .md files), cut to exact token counts with the model's
tokenizer.json when the `tokenizers` package is importable (otherwise ~4 characters a token), each slice different so
nothing is served from a prompt cache.  Standard library only, apart from that optional tokenizer.

    python pr952_bench.py --url http://127.0.0.1:8090 --tokenizer <pack>/tokenizer/tokenizer.json \
        --corpus <maya>/docs --label stock-r1 --out stock-r1.json [--single]
--single: a server that answers one request at a time (rows 2 and 3 are left out; row 7 records what happens).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import threading
import time
import os
import urllib.request

TEMP = float(os.environ.get("MC_TEMP", "0.7"))

END_TOKENS = {"154820": -100, "154827": -100, "154829": -100}   # GLM-5.3-Flash: <|endoftext|>, <|user|>, <|observation|>


GLM4_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*"
              r"|\s*[\r\n]+|\s+(?!\S)|\s+")


def load_tokenizer(path: str):
    """The model's tokenizer: a Hugging Face tokenizer.json, or Maya's pack folder (vocab.json + merges.txt, GPT-2
    byte-level BPE with GLM-4's pre-split) - the `tokenizers` package either way."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    p = pathlib.Path(path)
    d = p if p.is_dir() else p.parent
    if (d / "vocab.json").exists() and (d / "merges.txt").exists():
        t = Tokenizer(models.BPE.from_file(str(d / "vocab.json"), str(d / "merges.txt")))
        t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(GLM4_SPLIT), behavior="isolated"),
                                                   pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        t.decoder = decoders.ByteLevel()
        return t
    return Tokenizer.from_file(str(p))


class Corpus:
    def __init__(self, folder: str, tok_path: str | None):
        files = sorted(pathlib.Path(folder).glob("*.md"))
        self.text = "\n\n".join(f.read_text(encoding="utf-8", errors="replace") for f in files)
        self.tok = None
        if tok_path:
            try:
                self.tok = load_tokenizer(tok_path)
            except Exception as e:   # noqa: BLE001
                print(f"(no tokenizer: {e}; ~4 characters a token)")
        self.ids = self.tok.encode(self.text).ids if self.tok else None
        self.pos = 0

    def take(self, n: int) -> str:
        """The next n tokens of the corpus as text (wrapping round)."""
        if self.ids is None:
            s = self.text[self.pos:self.pos + 4 * n]
            self.pos = (self.pos + 4 * n) % max(1, len(self.text) - 4 * n)
            return s
        if self.pos + n > len(self.ids):
            self.pos = 0
        s = self.tok.decode(self.ids[self.pos:self.pos + n])
        self.pos += n
        return s


def stream(base: str, messages: list, max_tokens: int, rec: dict, t0: float) -> None:
    body = {"model": "default", "messages": messages, "max_tokens": max_tokens, "temperature": TEMP,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}, "logit_bias": END_TOKENS}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    rec.update(t_send=time.time() - t0, times=[], text="", usage={}, timings=None, error=None)
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for raw in r:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    c = json.loads(data)
                except ValueError:
                    continue
                for ch in c.get("choices") or []:
                    d = ch.get("delta") or {}
                    piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                    if piece:
                        rec["times"].append(time.time() - t0)
                        rec["text"] += piece
                rec["usage"] = c.get("usage") or rec["usage"]
                rec["timings"] = c.get("timings") or rec["timings"]
    except Exception as e:   # noqa: BLE001
        rec["error"] = repr(e)
    rec["t_done"] = time.time() - t0


def summary(rec: dict) -> dict:
    t = rec["times"]
    out = (rec.get("usage") or {}).get("completion_tokens") or len(t)
    first = t[0] if t else None
    s = {"ttft_s": round(first - rec["t_send"], 3) if first is not None else None, "chunks": len(t),
         "out_tokens": out, "prompt_tokens": (rec.get("usage") or {}).get("prompt_tokens"),
         "error": rec.get("error"), "text_head": rec["text"][:160]}
    if len(t) > 1:
        s["decode_tps"] = round((out - 1) / (t[-1] - t[0]), 2)
        s["max_gap_s"] = round(max(b - a for a, b in zip(t, t[1:])), 3)
    return s


def together(base: str, msgs: list, max_tokens: int, t0: float) -> tuple[list, dict]:
    recs = [{} for _ in msgs]
    th = [threading.Thread(target=stream, args=(base, m, max_tokens, r, t0)) for m, r in zip(msgs, recs)]
    for x in th:
        x.start()
    for x in th:
        x.join()
    starts = [r["times"][0] for r in recs if r["times"]]
    ends = [r["times"][-1] for r in recs if r["times"]]
    agg = {"streams": len(recs), "errors": [r["error"] for r in recs if r.get("error")]}
    if len(starts) == len(recs) and min(ends) > max(starts):
        lo, hi = max(starts), min(ends)
        n = sum(sum(1 for x in r["times"] if lo < x <= hi) for r in recs)
        agg.update(total_tps=round(n / (hi - lo), 2), window_s=round(hi - lo, 2),
                   per_stream_tps=[summary(r).get("decode_tps") for r in recs])
    else:
        agg["note"] = "the streams never all decoded at once (served one after another?)"
        agg["per_stream"] = [summary(r) for r in recs]
    agg["coherence"] = [coherence(r.get("text") or "") for r in recs]
    agg["texts"] = [r.get("text") or "" for r in recs]
    return recs, agg


def coherence(text: str) -> dict:
    """A rough check that an answer is text, not noise or a loop: the share of letters among non-space characters,
    distinct word 4-grams over all 4-grams, and the commonest word's share."""
    words = re.findall(r"[A-Za-z][A-Za-z']*", text)
    chars = [c for c in text if not c.isspace()]
    letters = sum(c.isalpha() for c in chars) / max(1, len(chars))
    grams = [tuple(w.lower() for w in words[i:i + 4]) for i in range(max(0, len(words) - 3))]
    distinct = len(set(grams)) / max(1, len(grams))
    top = 0.0
    if words:
        counts: dict = {}
        for w in words:
            counts[w.lower()] = counts.get(w.lower(), 0) + 1
        top = max(counts.values()) / len(words)
    return {"words": len(words), "letter_frac": round(letters, 3), "distinct_4gram": round(distinct, 3),
            "top_word_frac": round(top, 3), "ok": bool(len(words) >= 20 and letters > 0.5 and distinct > 0.6)}


def readme_set(a, base: str, user, t0: float, R: dict) -> None:
    """The Maya-p100 README set.  --set readme1 (a one-slot server): warm-up, prompts of 2K and 8K tokens (read rate
    and time to first token, two each), one conversation decoding 400 tokens (twice).  --set readme4 (a four-slot
    server): warm-up, then 1, 2 and 4 conversations decoding 400 tokens at once (each twice; the second is the row)."""
    def one(name: str, msgs: list, max_tokens: int) -> dict:
        rec: dict = {}
        stream(base, msgs, max_tokens, rec, t0)
        s = summary(rec)
        if s.get("ttft_s") and s.get("prompt_tokens"):
            s["read_tps"] = round(s["prompt_tokens"] / s["ttft_s"], 1)
        s["coherence"] = coherence(rec.get("text") or "")
        s["text"] = rec.get("text") or ""
        R[name] = s
        print(name, json.dumps({k: v for k, v in s.items() if k != "text"})[:300], flush=True)
        return rec

    one("warmup", user(64), 32)
    if a.set == "mc4":   # (maya-mc) quick A/B: four at once twice, two at once once
        for name, n in (("decode4_a", 4), ("decode4_b", 4), ("decode2_a", 2)):
            _, agg = together(base, [user(200) for _ in range(n)], 400, t0)
            R[name] = agg
            print(name, json.dumps({x: y for x, y in agg.items() if x != "texts"})[:300], flush=True)
        return
    if a.set in ("qa", "qa2"):   # (maya-mc) answer sets: MC_TEMP=0, questions with known answers, four at once
        QA2 = [("What is 47 * 38? Answer with the number only.", ["1786"]),
               ("What is 913 - 478? Answer with the number only.", ["435"]),
               ("What is 23 * 27 + 14? Answer with the number only.", ["635"]),
               ("A train travels 180 km in 2.5 hours. What is its average speed in km/h? Number only.", ["72"]),
               ("What is 17% of 300? Number only.", ["51"]),
               ("If x + 2x + 3x = 48, what is x? Number only.", ["8"]),
               ("What is 2^12? Number only.", ["4096"]),
               ("What is the sum of the integers from 1 to 50? Number only.", ["1275"]),
               ("How many seconds are in 2.5 hours? Number only.", ["9000"]),
               ("What is 0x1F in decimal? Number only.", ["31"]),
               ("What is 255 in hexadecimal? Answer like 0x...", ["0xff"]),
               ("What is 7! (seven factorial)? Number only.", ["5040"]),
               ("What is the greatest common divisor of 84 and 126? Number only.", ["42"]),
               ("What is the least common multiple of 12 and 18? Number only.", ["36"]),
               ("A rectangle is 14 by 9. What is its perimeter? Number only.", ["46"]),
               ("What is 1001 * 7? Number only.", ["7007"]),
               ("What is 144 / 0.12? Number only.", ["1200"]),
               ("In C#, what does `5 / 2` evaluate to for two ints? Number only.", ["2"]),
               ("In C#, what is `7 % 3`? Number only.", ["1"]),
               ("What is the binary representation of 13? Digits only.", ["1101"]),
               ("What is 3^5? Number only.", ["243"]),
               ("What is 999 * 999? Number only.", ["998001"]),
               ("A shirt costs $40 after a 20% discount. What was the original price in dollars? Number only.", ["50"]),
               ("What is the square of 37? Number only.", ["1369"])]
        QA = [("What is 17 * 23? Answer with the number only.", ["391"]),
              ("What is the capital of Australia? One word.", ["canberra"]),
              ("What is 1024 / 32? Answer with the number only.", ["32"]),
              ("Which planet is known as the Red Planet? One word.", ["mars"]),
              ("What is the chemical symbol for gold? Answer with the symbol only.", ["au"]),
              ("How many sides does a hexagon have? Answer with the number only.", ["6", "six"]),
              ("What is 15% of 200? Answer with the number only.", ["30"]),
              ("Who wrote 'Pride and Prejudice'? Name only.", ["austen"]),
              ("What is the square root of 169? Answer with the number only.", ["13"]),
              ("In C#, which keyword declares a constant? One word.", ["const"]),
              ("What is the boiling point of water at sea level in Celsius? Number only.", ["100"]),
              ("What is the largest ocean on Earth? Two words at most.", ["pacific"]),
              ("What is 2 to the power of 10? Number only.", ["1024"]),
              ("What gas do plants absorb from the air for photosynthesis? Name only.", ["carbon dioxide", "co2"]),
              ("What is 144 - 57? Number only.", ["87"]),
              ("How many minutes are in 3 hours? Number only.", ["180"]),
              ("What is the smallest prime number? Number only.", ["2", "two"]),
              ("Which language is Unity scripting mostly done in? One word.", ["c#", "csharp"]),
              ("What is 9 * 8 + 6? Number only.", ["78"]),
              ("What is the freezing point of water in Fahrenheit? Number only.", ["32"]),
              ("What is the capital of Japan? One word.", ["tokyo"]),
              ("How many bits are in a byte? Number only.", ["8", "eight"]),
              ("What is 1000 - 1? Number only.", ["999"]),
              ("Which element has the atomic number 1? One word.", ["hydrogen"])]
        if a.set == "qa2":
            QA = QA2
        right = 0
        R["qa"] = []
        for b in range(0, len(QA), 4):
            batch = QA[b:b + 4]
            _, agg = together(base, [[{"role": "user", "content": q}] for q, _ in batch], 48, t0)
            for (q, want), txt in zip(batch, agg["texts"]):
                ok = any(w in txt.lower() for w in want)
                right += ok
                R["qa"].append({"q": q, "a": txt, "ok": ok})
        R["qa_right"] = right
        print("qa", right, "of", len(QA), flush=True)
        return
    if a.set == "q0":   # (maya-mc) quality: MC_TEMP=0, one alone then four at once, the same prompts every run
        for k in ("a", "b"):
            one(f"q1_{k}", user(200), 200)
        _, agg = together(base, [user(200) for _ in range(4)], 200, t0)
        R["q4"] = agg
        print("q4", json.dumps({x: y for x, y in agg.items() if x != "texts"})[:300], flush=True)
        return
    if a.set == "readme1":
        for k in ("a", "b"):
            one(f"prompt_2k_{k}", user(2048), 16)
        for k in ("a", "b"):
            one(f"prompt_8k_{k}", user(8192), 16)
        for k in ("a", "b"):
            one(f"decode1_{k}", user(200), 400)
    else:
        for k in ("a", "b"):
            one(f"decode1_{k}", user(200), 400)
        for n in (2, 4):
            for k in ("a", "b"):
                _, agg = together(base, [user(200) for _ in range(n)], 400, t0)
                R[f"decode{n}_{k}"] = agg
                print(f"decode{n}_{k}", json.dumps({x: y for x, y in agg.items() if x != "texts"})[:300], flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--tokenizer")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--offset", type=int, default=0, help="corpus start (tokens), so rounds send different text")
    ap.add_argument("--set", default="pr952", choices=("pr952", "readme1", "readme4", "mc4", "q0", "qa", "qa2"),
                    help="pr952: PR #952's rows (default); readme1 / readme4: the Maya-p100 README set (see readme_set)")
    a = ap.parse_args()
    base = a.url.rstrip("/")
    C = Corpus(a.corpus, a.tokenizer)
    C.pos = a.offset
    t0 = time.time()
    R: dict = {"label": a.label, "single": a.single, "set": a.set}
    ask = "\n\nWrite a long, detailed explanation of the text above."

    def user(n: int, tail: str = ask) -> list:
        return [{"role": "user", "content": C.take(n) + tail}]

    if a.set != "pr952":
        readme_set(a, base, user, t0, R)
        R["wall_s"] = round(time.time() - t0, 1)
        pathlib.Path(a.out).write_text(json.dumps(R, indent=1))
        return 0

    def one(name: str, msgs: list, max_tokens: int) -> dict:
        rec: dict = {}
        stream(base, msgs, max_tokens, rec, t0)
        R[name] = summary(rec)
        print(name, json.dumps(R[name])[:300], flush=True)
        return rec

    one("warmup", user(64), 32)
    # 4: a 2.7K-token prompt; 6: a 210-token follow-up on it
    msgs4 = user(2700)
    r4 = one("r4_prompt_2700", msgs4, 64)
    msgs6 = msgs4 + [{"role": "assistant", "content": r4["text"]},
                     {"role": "user", "content": C.take(210) + "\n\nWhat does this add?"}]
    one("r6_followup_210", msgs6, 64)
    # 1: one conversation, 400-token answers (twice; the second is the row)
    one("r1_decode_a", user(200), 400)
    one("r1_decode_b", user(200), 400)
    if not a.single:
        # 2: four at once (a pair; the second is the row)
        for k in ("a", "b"):
            _, agg = together(base, [user(200) for _ in range(4)], 400, t0)
            R[f"r2_four_{k}"] = agg
            print(f"r2_four_{k}", json.dumps(agg)[:300], flush=True)
        # 3: three 5K-token conversations at once
        _, agg = together(base, [user(5000) for _ in range(3)], 400, t0)
        R["r3_three_5k"] = agg
        print("r3_three_5k", json.dumps(agg)[:300], flush=True)
    else:   # the same corpus position as a full run, so rows 5 and 7 send the same text as there
        for _ in range(8):
            user(200)
        for _ in range(3):
            user(5000)
    # 5: a 2.4K-token prompt after the other work
    one("r5_prompt_2400_after", user(2400), 64)
    # 7: a 5.7K-token prompt arriving beside a running answer
    ra: dict = {}
    rb: dict = {}
    ta = threading.Thread(target=stream, args=(base, user(200), 400, ra, t0))
    ta.start()
    while len(ra.get("times") or []) < 40 and ta.is_alive():
        time.sleep(0.05)
    tb = threading.Thread(target=stream, args=(base, user(5700), 64, rb, t0))
    tb.start()
    ta.join()
    tb.join()
    sa, sb = summary(ra), summary(rb)
    B_send = rb["t_send"]
    B_first = rb["times"][0] if rb["times"] else None
    during = [y - x for x, y in zip(ra["times"], ra["times"][1:]) if B_first is None or (y > B_send and x < B_first)]
    R["r7_beside"] = {"answer": sa, "prompt_5700": sb,
                      "answer_longest_freeze_s": round(max(during), 3) if during else None,
                      "answer_tokens_during_read": sum(1 for x in ra["times"] if B_first and B_send < x <= B_first),
                      "answer_done_before_prompt_first_token": bool(ra["times"] and B_first and ra["times"][-1] < B_first)}
    print("r7_beside", json.dumps(R["r7_beside"])[:400], flush=True)
    R["wall_s"] = round(time.time() - t0, 1)
    pathlib.Path(a.out).write_text(json.dumps(R, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
