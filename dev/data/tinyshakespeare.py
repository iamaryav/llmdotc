"""
Downloads tiny shakespeare and writes GPT-2 tokenized .bin shards for llmc/gpt.cu and llmc/gpt.py
(llm.c format: 256 int32 header [20240520, 1, num_tokens], then uint16 tokens), plus gpt2_tokenizer.bin
for decoding samples in gpt.cu.

python dev/data/tinyshakespeare.py
"""

import os
import urllib.request
import numpy as np
import tiktoken

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tinyshakespeare")
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def write_datafile(path, tokens):
    header = np.zeros(256, dtype=np.int32)
    header[0] = 20240520
    header[1] = 1
    header[2] = len(tokens)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.array(tokens, dtype=np.uint16).tobytes())
    print(f"wrote {len(tokens):,} tokens to {path}")


def write_tokenizer(enc, path):
    # llm.c tokenizer format v2: header [20240328, 2, vocab, eot], then (uint8 len, bytes) per token
    n = enc.max_token_value + 1
    header = np.zeros(256, dtype=np.uint32)
    header[:4] = [20240328, 2, n, enc.eot_token]
    with open(path, "wb") as f:
        f.write(header.tobytes())
        for i in range(n):
            b = enc.decode_bytes([i])
            f.write(bytes([len(b)]))
            f.write(b)
    print(f"wrote tokenizer to {path}")


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    txt = os.path.join(DATA_DIR, "tiny_shakespeare.txt")
    if not os.path.exists(txt):
        urllib.request.urlretrieve(URL, txt)
    text = open(txt).read()
    enc = tiktoken.get_encoding("gpt2")
    # each section (split on blank lines) starts with <|endoftext|>, like llm.c
    tokens = []
    for section in text.split("\n\n"):
        tokens.append(enc.eot_token)
        tokens.extend(enc.encode_ordinary(section + "\n\n"))
    val, train = tokens[:32768], tokens[32768:]
    write_datafile(os.path.join(DATA_DIR, "tiny_shakespeare_val.bin"), val)
    write_datafile(os.path.join(DATA_DIR, "tiny_shakespeare_train.bin"), train)
    write_tokenizer(enc, "gpt2_tokenizer.bin")
