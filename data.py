"""Training text: the Python standard library source that ships with your Python."""
import glob
import os


def load():
    root = os.path.dirname(os.__file__)
    text = ""
    for path in sorted(glob.glob(os.path.join(root, "*.py"))):
        with open(path, encoding="utf-8", errors="ignore") as f:
            text += "".join(c for c in f.read() if c == "\n" or 32 <= ord(c) < 127)
    chars = ["\n"] + [chr(i) for i in range(32, 127)]
    return text, {c: i for i, c in enumerate(chars)}, chars
