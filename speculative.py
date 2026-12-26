"""Greedy speculative decoding: the draft guesses k tokens, the target checks them in one pass."""
import torch


def crop(past, length):
    """Drop cache entries for rejected guesses."""
    return [(k[:, :, :length], v[:, :, :length]) for k, v in past]


@torch.inference_mode()
def plain(target, prompt, n):
    ids = list(prompt)
    logits, past = target(torch.tensor([ids]))
    out = [int(logits[0, -1].argmax())]
    while len(out) < n:
        logits, past = target(torch.tensor([[out[-1]]]), past)
        out.append(int(logits[0, -1].argmax()))
    return out, {"target_passes": len(out)}


@torch.inference_mode()
def speculative(target, draft, prompt, n, k=4):
    # first token comes from the target; after that the last token is always "not yet cached"
    logits, t_past = target(torch.tensor([prompt]))
    out = [int(logits[0, -1].argmax())]
    ids = list(prompt)
    _, d_past = draft(torch.tensor([ids]))
    passes, guessed, accepted = 1, 0, 0
    while len(out) < n:
        # 1. draft guesses k tokens
        guess, last = [], out[-1]
        d = d_past
        for _ in range(k):
            d_logits, d = draft(torch.tensor([[last]]), d)
            last = int(d_logits[0, -1].argmax())
            guess.append(last)
        # 2. target checks all guesses in one forward pass
        start = t_past[0][0].shape[2]
        logits, t_past = target(torch.tensor([[out[-1]] + guess]), t_past)
        truth = logits[0].argmax(-1).tolist()  # k + 1 predictions
        passes += 1
        # 3. keep the matching prefix, plus one token from the target itself
        m = 0
        while m < k and guess[m] == truth[m]:
            m += 1
        guessed += k
        accepted += m
        kept = [out[-1]] + guess[:m]
        out += guess[:m] + [truth[m]]
        t_past = crop(t_past, start + len(kept))
        # keep the draft cache in step: it must hold exactly the same tokens
        _, d_past = draft(torch.tensor([kept]), d_past)
    return out[:n], {"target_passes": passes, "accept_rate": accepted / max(guessed, 1)}
