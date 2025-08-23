import re, random
from collections import defaultdict, Counter
from typing import List, Tuple, Dict

# ---- SETTINGS (you can change these) ----
MODE = "word"        # Choose "word" for word-level or "char" for character-level text generation
ORDER = 2            # How many previous words/chars should be considered (2 means bigram model)
LOWERCASE = True     # Convert all text to lowercase for consistency
GEN_LENGTH = 120     # How many words/chars to generate in the output
TEMPERATURE = 1.0    # Controls creativity: low = repetitive, high = more random
SEED_TEXT = ""       # Optional: start the generation with this text

random.seed(42)      # Fix random seed so results are reproducible

# ---- LOAD INPUT TEXT (training data for our model) ----
text = """
Once upon a time in a small town, there was a curious student who loved to learn.
Every day, they wrote little stories and combined words in new ways.
Markov chains can mimic style by looking at what usually comes next.
The more they practiced, the better their language flow became.
"""

if LOWERCASE:
    text = text.lower()

# ---- SPLIT TEXT INTO TOKENS ----
def tokenize_text(text: str, mode: str) -> List[str]:
    if mode == "word":
        # Split into words and punctuation (e.g., "time." -> "time", ".")
        return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    elif mode == "char":
        # Each character becomes a token
        return list(text)
    else:
        raise ValueError("MODE must be 'word' or 'char'.")

tokens = tokenize_text(text, MODE)

# ---- BUILD MARKOV CHAIN MODEL ----
# The model maps a sequence of words (context) -> possible next words and their counts
Context = Tuple[str, ...]
Model = Dict[Context, Counter]

def build_markov(tokens: List[str], order: int) -> Model:
    model: Model = defaultdict(Counter)
    for i in range(len(tokens) - order):
        ctx = tuple(tokens[i:i+order])   # Take 'order' tokens as context
        nxt = tokens[i+order]           # The token that comes after the context
        model[ctx][nxt] += 1            # Count how often 'nxt' follows 'ctx'
    return model

model = build_markov(tokens, ORDER)

# ---- PICK NEXT WORD BASED ON PROBABILITIES ----
def sample_from_counter(counter: Counter, temperature: float = 1.0) -> str:
    items, counts = zip(*counter.items())
    if temperature <= 0:
        # Always pick the most frequent next word
        return items[counts.index(max(counts))]
    # Add randomness: higher temperature = more diverse words
    scaled = [c ** (1.0/temperature) for c in counts]
    s = sum(scaled)
    probs = [x/s for x in scaled]
    r = random.random()
    cum = 0.0
    for item, p in zip(items, probs):
        cum += p
        if r <= cum:
            return item
    return items[-1]  # Fallback

# ---- STARTING POINT (first context to begin generation) ----
def choose_start_context(tokens: List[str], order: int, seed_text: str = "") -> Tuple[str, ...]:
    if seed_text:
        # If user provides a seed text, start with that
        seed_tokens = tokenize_text(seed_text, MODE)
        if len(seed_tokens) >= order:
            return tuple(seed_tokens[-order:])
        else:
            prefix = tokens[: order - len(seed_tokens)]
            return tuple(prefix + seed_tokens)
    # Otherwise, pick a random starting point from the training text
    start = random.randint(0, len(tokens)-order-1)
    return tuple(tokens[start:start+order])

# ---- JOIN TOKENS BACK INTO READABLE TEXT ----
def detokenize(tokens: List[str], mode: str) -> str:
    if mode == "char":
        return "".join(tokens)   # Just glue characters together
    out = []
    for i, tok in enumerate(tokens):
        # Add spaces between words, but not before punctuation
        if i>0 and re.match(r"\w", tok) and re.match(r"\w", tokens[i-1]):
            out.append(" ")
        if i>0 and re.match(r"\w", tok) and re.match(r"[^\w\s]", tokens[i-1]):
            out.append(" ")
        out.append(tok)
    return "".join(out)

# ---- MAIN FUNCTION TO GENERATE TEXT ----
def generate_text(model: Model, tokens: List[str], order: int, length: int, temperature: float, seed_text: str = "") -> str:
    if not model:
        return "Model is empty. Provide a larger text to train."
    ctx = choose_start_context(tokens, order, seed_text)
    gen = list(ctx)
    for _ in range(length):
        counter = model.get(ctx)
        if not counter:
            # If no continuation found, restart with a random context
            ctx = choose_start_context(tokens, order, "")
            gen.extend(list(ctx))
            continue
        nxt = sample_from_counter(counter, temperature=temperature)
        gen.append(nxt)
        ctx = tuple(gen[-order:])   # Shift context window
    return detokenize(gen, MODE)

# ---- RUN EXAMPLES ----
print("=== SAMPLE (T=1.0, balanced) ===")
print(generate_text(model, tokens, ORDER, GEN_LENGTH, temperature=1.0, seed_text=SEED_TEXT)[:500])

print("\n=== SAMPLE (T=0.7, safer/less random) ===")
print(generate_text(model, tokens, ORDER, GEN_LENGTH, temperature=0.7, seed_text=SEED_TEXT)[:500])

print("\n=== SAMPLE (T=1.3, more random/creative) ===")
print(generate_text(model, tokens, ORDER, GEN_LENGTH, temperature=1.3, seed_text=SEED_TEXT)[:500])
