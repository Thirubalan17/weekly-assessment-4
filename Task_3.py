import numpy as np
import matplotlib.pyplot as plt
from transformers import pipeline

np.random.seed(42)

def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


## Single-Head Self-Attention (4 tokens, embedding dim d_model = 8)

seq_len, d_model = 4, 8
X = np.random.randn(seq_len, d_model)

W_q = np.random.randn(d_model, d_model)
W_k = np.random.randn(d_model, d_model)
W_v = np.random.randn(d_model, d_model)

Q = X @ W_q
K = X @ W_k
V = X @ W_v

scores = (Q @ K.T) / np.sqrt(d_model)
attention_weights = softmax(scores)
single_head_output = attention_weights @ V

print("=== 1. Single-Head Self-Attention ===")
print("Attention weights (4x4):\n", np.round(attention_weights, 4))
print("Row sums:", np.round(attention_weights.sum(axis=-1), 6))
print("Output shape:", single_head_output.shape, "\n")


## Multi-Head Self-Attention (2 heads, concatenate + output projection)

num_heads = 2
## 4 dimensions per head
d_head = d_model // num_heads  
heads = []

for h in range(num_heads):
    W_qh = np.random.randn(d_model, d_head)
    W_kh = np.random.randn(d_model, d_head)
    W_vh = np.random.randn(d_model, d_head)

    Q_h, K_h, V_h = X @ W_qh, X @ W_kh, X @ W_vh
    weights_h = softmax((Q_h @ K_h.T) / np.sqrt(d_head))
    heads.append(weights_h @ V_h)

## Concatenate along feature axis -> (4, 8) and apply output projection W_o
concat_heads = np.concatenate(heads, axis=-1)
W_o = np.random.randn(d_model, d_model)
mha_output = concat_heads @ W_o

print(" 2. Multi-Head Self-Attention (2 Heads) ")
print("Concatenated shape:", concat_heads.shape)
print("Projected output shape:", mha_output.shape, "\n")


## Sinusoidal Positional Encoding (10 positions, 8 dimensions) and Plot
def positional_encoding(max_pos: int, d_dim: int) -> np.ndarray:
    pe = np.zeros((max_pos, d_dim))
    positions = np.arange(max_pos)[:, np.newaxis]               # (10, 1)
    div_term = np.exp(np.arange(0, d_dim, 2) * -(np.log(10000.0) / d_dim))
    pe[:, 0::2] = np.sin(positions * div_term)
    pe[:, 1::2] = np.cos(positions * div_term)
    return pe

pe_matrix = positional_encoding(max_pos=10, d_dim=8)

plt.figure(figsize=(8, 4))
plt.imshow(pe_matrix, cmap="coolwarm", aspect="auto")
plt.colorbar(label="Encoding Value")
plt.xlabel("Embedding Dimension (0–7)")
plt.ylabel("Token Position (0–9)")
plt.title("Sinusoidal Positional Encoding (10 Positions x 8 Dimensions)")
plt.tight_layout()
plt.savefig("positional_encoding.png")



## Hugging Face: Fill-Mask (BERT) & Text-Generation (GPT-2)

print("3. Hugging Face Pipelines ")
unmasker = pipeline("fill-mask", model="bert-base-uncased")
mask_res = unmasker("Transformers process all tokens in [MASK].", top_k=1)[0]
print(f"BERT fill-mask: '{mask_res['sequence']}' (score: {mask_res['score']:.3f})")

generator = pipeline("text-generation", model="gpt2")
gen_res = generator("Artificial intelligence is transforming", max_new_tokens=15, num_return_sequences=1)[0]
print(f"GPT-2 generation: '{gen_res['generated_text'].strip()}'")
