"""Download the official LFM3-1.7B Q4_K_M GGUF (roadmap step 6).

Prints the snapshot path of the GGUF file; pass that path to the other GGUF
tools via --gguf (tools/gguf_q6k.py, tools/gguf_screen.py, tools/gguf_red_test.py,
tools/gguf_reference.py). The default `cache/gguf/LFM3-1.7B-Q4_K_M.gguf` used by
those tools is a convenience path, not what this script writes.

Usage: python tools/gguf_download.py [--cache cache/gguf]
"""
import argparse
from huggingface_hub import hf_hub_download

REPO = 'LiquidAI/LFM3-1.7B-GGUF'
REVISION = 'cd0c74c575b5c416f3011b5b4c298077f26ca8c2'
FILE = 'LFM3-1.7B-Q4_K_M.gguf'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='cache/gguf')
    args = ap.parse_args()
    print(hf_hub_download(REPO, FILE, revision=REVISION, cache_dir=args.cache))


if __name__ == '__main__':
    main()
