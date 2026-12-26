"""Train both models. Run: python train.py"""
import argparse
import time
import torch
import torch.nn.functional as F
from data import load
from model import draft_model, target_model


def train(model, data, steps, name, batch=24, length=128):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    start = time.time()
    for step in range(steps):
        ix = torch.randint(len(data) - length - 1, (batch,))
        x = torch.stack([data[i:i + length] for i in ix])
        y = torch.stack([data[i + 1:i + length + 1] for i in ix])
        loss = F.cross_entropy(model(x)[0].flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == steps - 1:
            print(f"{name} step {step} loss {loss.item():.3f} ({time.time() - start:.0f}s)", flush=True)
    torch.save(model.state_dict(), f"{name}.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft-steps", type=int, default=1500)
    ap.add_argument("--target-steps", type=int, default=1200)
    args = ap.parse_args()
    torch.manual_seed(0)
    text, stoi, chars = load()
    data = torch.tensor([stoi[c] for c in text])
    held = len(data) // 20  # last 5% is never trained on; bench.py takes prompts from it
    train(draft_model(len(chars)), data[:-held], args.draft_steps, "draft")
    train(target_model(len(chars)), data[:-held], args.target_steps, "target")
