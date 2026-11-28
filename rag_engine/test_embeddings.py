
from sentence_transformers import SentenceTransformer

# Load the embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Example sentences
sentences = [
    "Heart murmurs may be detected during auscultation.",
    "A doctor listens to abnormal heart sounds.",
    "The weather is sunny today."
]

# Convert sentences into numerical vectors
embeddings = model.encode(sentences)

print("Number of sentences:", len(sentences))
print("Embedding shape:", embeddings.shape)

# Compare semantic similarity
similarities = model.similarity(embeddings, embeddings)

print("\nSimilarity with the first sentence:")
for i, sentence in enumerate(sentences):
    print(sentence)
    print("Score:", round(float(similarities[0][i]), 4))
    print("--------------------")
