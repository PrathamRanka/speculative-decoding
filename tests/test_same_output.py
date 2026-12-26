"""Speculative decoding must give the same greedy output as plain decoding, even with a bad draft."""
import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import draft_model, target_model
from speculative import plain, speculative


def test_same_output():
    torch.manual_seed(0)
    target, draft = target_model(96).double().eval(), draft_model(96).double().eval()
    prompt = list(range(20))
    expected, _ = plain(target, prompt, 40)
    for d in (draft, target):  # a useless draft, then a perfect one
        for k in (1, 4):
            out, _ = speculative(target, d, prompt, 40, k)
            assert out == expected


if __name__ == "__main__":
    test_same_output()
    print("ok: same output with a bad draft and a perfect draft")
