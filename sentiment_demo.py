from transformers import pipeline

# First run downloads the model (~270MB) — cached after that
classifier = pipeline("sentiment-analysis")

# Single input
result = classifier("I love open source models!")
print(result)
# [{'label': 'POSITIVE', 'score': 0.9998}]

# Batch input — multiple texts at once
results = classifier([
    "This is the best tutorial I've ever read",
    "I hate waiting for downloads",
    "The weather is okay today",
    "This code is absolutely terrible and broken",
    "I'm so excited to learn about local models",
])

for text, res in zip([
    "This is the best tutorial I've ever read",
    "I hate waiting for downloads",
    "The weather is okay today",
    "This code is absolutely terrible and broken",
    "I'm so excited to learn about local models",
], results):
    print(f"  {res['label']:>8} ({res['score']:.3f})  {text}")