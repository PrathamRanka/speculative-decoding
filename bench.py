"""Compare plain and speculative decoding. Run after train.py: python bench.py"""
import time
import torch
from data import load
from model import draft_model, target_model
from speculative import plain, speculative

N, PROMPT = 200, 64


def main():
    torch.set_num_threads(1)
    text, stoi, chars = load()
    target, draft = target_model(len(chars)).eval(), draft_model(len(chars)).eval()
    target.load_state_dict(torch.load("target.pt", weights_only=True))
    draft.load_state_dict(torch.load("draft.pt", weights_only=True))
    held = text[-len(text) // 20:]
    prompts = [[stoi[c] for c in held[i:i + PROMPT]] for i in range(0, 20 * 5000, 5000)]
    plain(target, prompts[0], 20)  # warm up

    base, start = [], time.perf_counter()
    for p in prompts:
        base.append(plain(target, p, N)[0])
    base_s = time.perf_counter() - start
    print(f"{'mode':<10}{'accept':>8}{'target passes':>15}{'seconds':>10}{'speedup':>9}{'same output':>13}")
    print(f"{'plain':<10}{'-':>8}{N * len(prompts):>15}{base_s:>10.2f}{1.0:>8.2f}x{'-':>13}")
    for k in (1, 2, 4, 8):
        passes, rates, same, start = 0, [], 0, time.perf_counter()
        for p, expected in zip(prompts, base):
            out, stats = speculative(target, draft, p, N, k)
            passes += stats["target_passes"]
            rates.append(stats["accept_rate"])
            same += out == expected
        s = time.perf_counter() - start
        print(f"{'k=' + str(k):<10}{sum(rates) / len(rates):>7.0%}{passes:>15}{s:>10.2f}"
              f"{base_s / s:>8.2f}x{same:>10}/{len(prompts)}")


if __name__ == "__main__":
    main()
