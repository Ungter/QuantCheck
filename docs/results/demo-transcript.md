# CertHead demo transcript — stock vs screened llama.cpp

Official `LFM3-1.7B-Q4_K_M.gguf` (revision `cd0c74c575b5c416f3011b5b4c298077f26ca8c2`),
pinned llama.cpp `e922afc6eaafefa3aafe1ef5a806643171b46841` with the CertHead patch
(`CERTHEAD_SCREEN=1`). 3 prompts x 24 greedy steps; the screened
run reads the same file, screens the tied Q6_K head and rescores the survivors with
llama.cpp's own Q6_K x Q8_K kernel.

## Prompt 1

```
The capital of France is
```

- dense: ' Paris, and the capital of Japan is Tokyo. The capital of Brazil is Brasília, and the capital of Australia is'
- screened: ' Paris, and the capital of Japan is Tokyo. The capital of Brazil is Brasília, and the capital of Australia is'
- identical token IDs: True (24 tokens)

## Prompt 2

```
1, 1, 2, 3, 5, 8,
```

- dense: ' 10, 11, 12, 14, 15, 16, 17, 18,'
- screened: ' 10, 11, 12, 14, 15, 16, 17, 18,'
- identical token IDs: True (24 tokens)

## Prompt 3

```
def binary_search(values, key):
    
```

- dense: ' def binary_search(values, key):\n         def binary_search(values, key):\n             def binary_search(values, key):\n                '
- screened: ' def binary_search(values, key):\n         def binary_search(values, key):\n             def binary_search(values, key):\n                '
- identical token IDs: True (24 tokens)

All screened runs returned the stock greedy token sequence.
