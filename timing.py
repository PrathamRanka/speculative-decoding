"""How cheap is the draft really? Time one decoding step of each model."""
import statistics
import time
import torch
from model import draft_model, target_model


def step_ms(model, new_tokens, context=128, reps=200):
    _, past = model(torch.zeros(1, context, dtype=torch.long))
    x = torch.zeros(1, new_tokens, dtype=torch.long)
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        model(x, past)
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        target, draft = target_model(96).eval(), draft_model(96).eval()
        for name, model in (("draft", draft), ("target", target)):
            params = sum(p.numel() for p in model.parameters())
            print(f"{name:<7}{params / 1e6:>6.2f}M params{step_ms(model, 1):>8.2f} ms per step")
        print(f"target checking 5 tokens in one pass: {step_ms(target, 5):.2f} ms")
