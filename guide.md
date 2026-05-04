## The Big Picture

We built a **transformer-based language model** — the same architecture behind GPT, LLaMA, and other modern LLMs. It predicts the next token in a sequence.

The flow is:
tokens → embeddings → transformer blocks → final norm → logits

---

## Component Breakdown

### 1. **RMSNorm (Root Mean Square Normalization)**

```python
rms = sqrt(mean(x²))
output = (x / rms) * learnable_weight
```

**Why not LayerNorm?** RMSNorm is simpler and faster. It skips the mean-centering step that LayerNorm does, which saves computation without hurting performance. Used in LLaMA, Mistral, etc.

**What it does:** Stabilizes training by normalizing activations so they don't explode or vanish as they pass through many layers.

---

### 2. **Rotary Position Embeddings (RoPE)**

Traditional transformers add position info as a separate embedding. RoPE **rotates** the query and key vectors based on their position.

```python
# Precompute rotation angles
freqs = position * (1 / 10000^(2i/d))
cos, sin = cos(freqs), sin(freqs)

# Rotate vectors
q_rotated = q * cos + rotate_half(q) * sin
k_rotated = k * cos + rotate_half(k) * sin
```

**Why it's better:**

- Encodes **relative** positions naturally (attention between positions 5→7 looks the same as 105→107)
- Works well for long sequences
- No learned parameters needed

**The rotation trick:** Split the vector in half, swap and negate one half, then blend with sin/cos. This creates a rotation in 2D subspaces.

---

### 3. **Grouped Query Attention (GQA)**

Standard attention has separate K, V heads for each Q head:
8 Q heads → 8 K heads, 8 V heads

GQA **shares** K/V heads across multiple Q heads:
8 Q heads → 2 K heads, 2 V heads (each K/V serves 4 Q heads)

**Why?** Massive memory savings during inference (especially for long contexts) with minimal quality loss. Used in LLaMA 2, Mistral.

**Implementation detail:**

```python
# Repeat K/V to match Q heads
k = k[:, :, :, None, :].expand(...).reshape(...)  # 2 → 8 heads
```

---

### 4. **SwiGLU Activation**

Traditional FFN:

```python
FFN(x) = W2(ReLU(W1(x)))
```

SwiGLU:

```python
FFN(x) = W3(SiLU(W1(x)) ⊙ W2(x))
```

**What's happening:**

- `W1(x)` and `W2(x)` create two parallel projections
- `SiLU` (Swish) is a smooth activation: $x \cdot \sigma(x)$
- `⊙` is element-wise multiplication (the "gating" mechanism)
- `W3` projects back to model dimension

**Why?** The gating mechanism lets the network dynamically control information flow. Empirically outperforms ReLU/GELU in LLMs.

---

### 5. **Shared Input/Output Embeddings**

```python
self.embed = nn.Embedding(vocab_size, dim)
self.lm_head = nn.Linear(dim, vocab_size)
self.lm_head.weight = self.embed.weight  # Share weights!
```

**Why share?**

- Reduces parameters (vocab_size × dim saved)
- The embedding matrix already learned "what each token means" — reusing it for prediction makes sense
- Used in GPT-2, BERT, T5

---

## How Attention Works (Step-by-Step)

```python
# 1. Project input to Q, K, V
q = Wq(x)  # (batch, seq, n_heads, head_dim)
k = Wk(x)  # (batch, seq, n_kv_heads, head_dim)
v = Wv(x)

# 2. Apply positional encoding
q, k = RoPE(q, k)

# 3. Repeat K/V for grouped queries
k = repeat_kv(k)  # Now matches Q's head count
v = repeat_kv(v)

# 4. Compute attention scores
scores = (Q @ K^T) / sqrt(head_dim)  # Scaled dot-product

# 5. Apply causal mask (for autoregressive generation)
scores = mask_fill(scores, -inf)  # Can't attend to future tokens

# 6. Softmax → attention weights
attn = softmax(scores)

# 7. Weighted sum of values
output = attn @ V
```

**The mask:** For language modeling, token at position $i$ can only see positions $≤ i$ (causal/autoregressive). The mask sets future positions to $-\infty$ before softmax.

---

## The Transformer Block

```python
x = x + Attention(RMSNorm(x))      # Pre-norm + residual
x = x + FeedForward(RMSNorm(x))    # Pre-norm + residual
```

**Pre-norm vs Post-norm:** We normalize _before_ the layer (pre-norm). This is more stable for deep network
Here’s the core idea of what we built, step by step, in plain terms.

---

### 1. Overall structure

A transformer language model takes token IDs → turns them into vectors → pushes them through blocks → predicts the next tokens.

Each **block** does:

1. Normalize its inputs.
2. Do multi‑head self‑attention (queries attend to other tokens).
3. Do a feed‑forward transformation with a non‑linear activation.
4. Add skip connections so gradients flow smoothly.

---

### 2. RMSNorm

Instead of `LayerNorm`, we normalize each vector by its **root‑mean‑square** magnitude.  
It keeps activations at a stable scale using fewer operations:
\[
x\_\text{norm} = \frac{x}{\sqrt{\text{mean}(x^2)+\epsilon}} \times w
\]
Used in LLaMA‑type models for efficiency.

---

### 3. RoPE (Rotary Position Embedding)

We need position info so the model knows token order.  
RoPE rotates each query/key vector in a way that encodes _relative_ positions using sine/cosine patterns.

Advantages:

- Works well for long sequences.
- No learnable parameters.
- Encodes relative position naturally.

---

### 4. GQA (Grouped Query Attention)

Normal attention has a separate set of keys/values for every head.  
GQA makes multiple query heads share the same keys/values to save memory:

- If we have 8 query heads but only 2 key/value heads, each pair of Q heads shares one K/V set.

It barely changes output quality but is faster.

---

### 5. SwiGLU feed‑forward

A smarter activation than ReLU or GELU:
\[
\text{output} = W_3 \big(\text{silu}(W_1x) \odot W_2x\big)
\]
It multiplies two parallel linear projections; the SiLU function \(x\sigma(x)\) gives smooth gating behavior.

---

### 6. Shared input/output embeddings

The vocabulary embedding used to turn token IDs into vectors is reused for the final prediction layer:
\[
\text{logits} = x W\_\text{embed}^\top
\]
That cuts parameters and links token meaning with output prediction.

---

### 7. What happens in one forward pass

1. **Embedding:** convert IDs to vectors.
2. **Blocks:** each block applies
   - RMSNorm → GQA → residual add
   - RMSNorm → SwiGLU → residual add
3. **Final norm:** stabilize again.
4. **Output layer:** multiply by embedding matrix → logits over vocabulary.

Shape of output: `(batch, seq, vocab_size)`.
