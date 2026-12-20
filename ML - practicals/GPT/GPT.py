import torch
import torch.nn as nn
from torch.nn import functional as F


# =====================================================
# 1. HYPERPARAMETERS
# =====================================================

batch_size = 64
block_size = 256
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
eval_iters = 200

n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2

device = 'cuda' if torch.cuda.is_available() else 'cpu'

torch.manual_seed(1337)

print("Device:", device)


# =====================================================
# 2. LOAD DATASET
# =====================================================

with open('The-Way-of-the-Superior-Man.txt',
          'r', encoding='utf-8') as f:

    text = f.read()

print("Total characters:", len(text))


# =====================================================
# 3. CREATE VOCABULARY
# =====================================================

# Extract all unique characters from the text

chars = sorted(list(set(text)))

# Total number of unique characters

vocab_size = len(chars)

print("Vocabulary size:", vocab_size)


# Character to integer mapping

stoi = {ch: i for i, ch in enumerate(chars)}

# Integer to character mapping

itos = {i: ch for i, ch in enumerate(chars)}


# Encoder: text -> integers

def encode(s):
    return [stoi[c] for c in s]


# Decoder: integers -> text

def decode(l):
    return ''.join([itos[i] for i in l])


# =====================================================
# 4. CONVERT DATA INTO TENSOR
# =====================================================

data = torch.tensor(encode(text), dtype=torch.long)

# 90% training data and 10% validation data

n = int(0.9 * len(data))

train_data = data[:n]
val_data = data[n:]

if len(train_data) <= block_size or len(val_data) <= block_size:
    raise ValueError(
        "Dataset is too small for block_size. "
        "Reduce block_size or use a larger dataset."
    )


# =====================================================
# 5. DATA LOADER
# =====================================================

def get_batch(split):

    # Select training or validation data

    data = train_data if split == 'train' else val_data

    # Random starting positions

    ix = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    # Input sequences

    x = torch.stack([
        data[i:i + block_size] for i in ix
    ])

    # Target sequences: shifted by one position

    y = torch.stack([
        data[i + 1:i + block_size + 1] for i in ix
    ])

    # Move tensors to selected device

    x = x.to(device)
    y = y.to(device)

    return x, y


# =====================================================
# 6. SINGLE ATTENTION HEAD
# =====================================================

class Head(nn.Module):

    def __init__(self, head_size):

        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # Prevent the model from looking at future tokens

        self.register_buffer(
            'tril',
            torch.tril(torch.ones(block_size, block_size))
        )

        self.dropout = nn.Dropout(dropout)


    def forward(self, x):

        B, T, C = x.shape

        # Generate Key, Query and Value

        k = self.key(x)
        q = self.query(x)

        # Calculate attention scores

        wei = q @ k.transpose(-2, -1)

        # Scale attention scores

        wei = wei * (k.shape[-1] ** -0.5)

        # Apply causal mask

        wei = wei.masked_fill(
            self.tril[:T, :T] == 0,
            float('-inf')
        )

        # Convert scores into probabilities

        wei = F.softmax(wei, dim=-1)

        wei = self.dropout(wei)

        # Weighted aggregation of values

        v = self.value(x)

        out = wei @ v

        return out


# =====================================================
# 7. MULTI-HEAD ATTENTION
# =====================================================

class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):

        super().__init__()

        # Multiple attention heads

        self.heads = nn.ModuleList([
            Head(head_size) for _ in range(num_heads)
        ])

        # Combine outputs from all heads

        self.proj = nn.Linear(
            head_size * num_heads,
            n_embd
        )

        self.dropout = nn.Dropout(dropout)


    def forward(self, x):

        # Run attention heads in parallel

        out = torch.cat(
            [h(x) for h in self.heads],
            dim=-1
        )

        out = self.proj(out)

        out = self.dropout(out)

        return out


# =====================================================
# 8. FEED-FORWARD NETWORK
# =====================================================

class FeedForward(nn.Module):

    def __init__(self, n_embd):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(n_embd, 4 * n_embd),

            nn.ReLU(),

            nn.Linear(4 * n_embd, n_embd),

            nn.Dropout(dropout)
        )


    def forward(self, x):

        return self.net(x)


# =====================================================
# 9. TRANSFORMER BLOCK
# =====================================================

class Block(nn.Module):

    def __init__(self, n_embd, n_head):

        super().__init__()

        # Embedding dimension must be divisible by head count

        head_size = n_embd // n_head

        self.sa = MultiHeadAttention(
            n_head,
            head_size
        )

        self.ffwd = FeedForward(n_embd)

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)


    def forward(self, x):

        # Self-attention + residual connection

        x = x + self.sa(self.ln1(x))

        # Feed-forward + residual connection

        x = x + self.ffwd(self.ln2(x))

        return x


# =====================================================
# 10. GPT LANGUAGE MODEL
# =====================================================

class GPTLanguageModel(nn.Module):

    def __init__(self):

        super().__init__()

        # Token embeddings

        self.token_embedding_table = nn.Embedding(
            vocab_size,
            n_embd
        )

        # Positional embeddings

        self.position_embedding_table = nn.Embedding(
            block_size,
            n_embd
        )

        # Stack Transformer blocks

        self.blocks = nn.Sequential(*[
            Block(n_embd, n_head)
            for _ in range(n_layer)
        ])

        # Final normalization

        self.ln_f = nn.LayerNorm(n_embd)

        # Output layer

        self.lm_head = nn.Linear(n_embd, vocab_size)

        # Initialize weights

        self.apply(self._init_weights)


    def _init_weights(self, module):

        if isinstance(module, nn.Linear):

            torch.nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):

            torch.nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )


    # =================================================
    # FORWARD PASS
    # =================================================

    def forward(self, idx, targets=None):

        B, T = idx.shape

        # Convert token IDs into embeddings

        tok_emb = self.token_embedding_table(idx)

        # Generate positional embeddings

        pos_emb = self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )

        # Combine token and positional embeddings

        x = tok_emb + pos_emb

        # Pass through Transformer blocks

        x = self.blocks(x)

        # Final normalization

        x = self.ln_f(x)

        # Generate vocabulary logits

        logits = self.lm_head(x)

        # Calculate loss during training

        if targets is None:

            loss = None

        else:

            B, T, C = logits.shape

            logits = logits.reshape(B * T, C)

            targets = targets.reshape(B * T)

            loss = F.cross_entropy(logits, targets)

        return logits, loss


    # =================================================
    # GENERATE NEW TOKENS
    # =================================================

    @torch.no_grad()

    def generate(self, idx, max_new_tokens):

        for _ in range(max_new_tokens):

            # Keep only the last block_size tokens

            idx_cond = idx[:, -block_size:]

            # Get predictions

            logits, loss = self(idx_cond)

            # Select the last time-step predictions

            logits = logits[:, -1, :]

            # Convert logits into probabilities

            probs = F.softmax(logits, dim=-1)

            # Sample the next token

            idx_next = torch.multinomial(
                probs,
                num_samples=1
            )

            # Add the new token to the sequence

            idx = torch.cat(
                (idx, idx_next),
                dim=1
            )

        return idx


# =====================================================
# 11. CREATE MODEL
# =====================================================

model = GPTLanguageModel().to(device)

print(
    sum(p.numel() for p in model.parameters()) / 1e6,
    'M parameters'
)


# =====================================================
# 12. OPTIMIZER
# =====================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)


# =====================================================
# 13. ESTIMATE LOSS
# =====================================================

@torch.no_grad()

def estimate_loss():

    out = {}

    model.eval()

    for split in ['train', 'val']:

        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):

            X, Y = get_batch(split)

            logits, loss = model(X, Y)

            losses[k] = loss.item()

        out[split] = losses.mean().item()

    model.train()

    return out


# =====================================================
# 14. TRAINING LOOP
# =====================================================

for iter in range(max_iters):

    # Evaluate model periodically

    if iter % eval_interval == 0 or iter == max_iters - 1:

        losses = estimate_loss()

        print(
            f"Step {iter}: "
            f"Train loss {losses['train']:.4f}, "
            f"Val loss {losses['val']:.4f}"
        )

    # Get training batch

    xb, yb = get_batch('train')

    # Forward pass

    logits, loss = model(xb, yb)

    # Reset gradients

    optimizer.zero_grad(set_to_none=True)

    # Backpropagation

    loss.backward()

    # Update model parameters

    optimizer.step()


# =====================================================
# 15. GENERATE TEXT
# =====================================================

model.eval()

# Start with token ID 0

context = torch.zeros(
    (1, 1),
    dtype=torch.long,
    device=device
)

# Generate 500 new characters

generated = model.generate(
    context,
    max_new_tokens=500
)

# Convert generated token IDs back into text

output_text = decode(generated[0].tolist())

print("\nGENERATED TEXT:\n")

print(output_text)


# =====================================================
# 16. SAVE GENERATED TEXT
# =====================================================

with open('generated_text.txt', 'w', encoding='utf-8') as f:

    f.write(output_text)

print("\nGenerated text saved successfully!")