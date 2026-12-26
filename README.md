# speculative-decoding

A small PyTorch demo: a draft model guesses, a bigger target model checks.


## Run it

```bash
pip install -r requirements.txt
python tests/test_same_output.py  # same greedy output as plain decoding
python train.py                   # about 12 minutes on 2 CPU cores
python bench.py
python timing.py
```

## Results

20 prompts, 200 tokens each, 1 CPU thread. Two runs of `bench.py`.

| guess length k | accept rate | target passes | speed vs plain |
|---|---|---|---|
| plain | - | 4000 | 1.00x |
| 1 | 60% | 2551 | 0.90x to 1.12x |
| 2 | 48% | 2158 | 1.01x to 1.12x |
| 4 | 36% | 1855 | 0.88x to 1.00x |
| 8 | 25% | 1698 | 0.68x to 0.81x |

Every output matched plain greedy decoding (20/20).

## Why fewer passes did not mean faster

One step took 0.46 ms for the draft (0.15M parameters) and 2.76 ms for the target (4.92M).
Checking 5 tokens took 3.51 ms. The draft is only about 6x cheaper, and it runs once per guess,
so its cost eats what the target saves.

## Limits

- Tiny character-level models trained on the Python standard library. Not a real LLM.
- CPU only, batch size 1, greedy decoding only (no sampling).
- The target has a max context of 512 characters.
