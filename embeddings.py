import numpy as np
from sentence_transformers import SentenceTransformer

# Load an embedding model (~130MB first time)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Five sentences — some similar, some not
sentences = [
    "How do I reset my password?",
    "I forgot my login credentials",
    "What's the weather like today?",
    "The forecast says it will rain tomorrow",
    "My account is locked and I can't sign in",
]

# Generate embeddings — each sentence becomes a 384-dimensional vector
embeddings = model.encode(sentences)

print(f"Embedding shape: {embeddings.shape}")
print(f"Each sentence becomes a vector of {embeddings.shape[1]} numbers\n")

# Compute cosine similarity between all pairs
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Print similarity matrix
print("COSINE SIMILARITY MATRIX")
print(f"{'':>45}", end="")
for i in range(len(sentences)):
    print(f"  [{i}]", end="")
print()

for i, sent_i in enumerate(sentences):
    label = sent_i[:42] + "..." if len(sent_i) > 45 else sent_i
    print(f"[{i}] {label:<42}", end="")
    for j in range(len(sentences)):
        sim = cosine_similarity(embeddings[i], embeddings[j])
        print(f" {sim:.2f}", end="")
    print()

# Find the most similar pair (excluding self-similarity)
print("\nMOST SIMILAR PAIRS:")
pairs = []
for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        sim = cosine_similarity(embeddings[i], embeddings[j])
        pairs.append((sim, i, j))

pairs.sort(reverse=True)
for sim, i, j in pairs[:3]:
    print(f"  {sim:.3f}  [{i}] \"{sentences[i]}\"")
    print(f"          [{j}] \"{sentences[j]}\"")
    print()