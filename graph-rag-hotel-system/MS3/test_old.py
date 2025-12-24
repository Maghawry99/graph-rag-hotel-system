# ============================================================
# Full MS3 Combined Test Script
# Embeddings + Semantic Search + Intent → Entities → Retrieval
# ============================================================

from modules.embeddings import EmbeddingsEngine
from modules.intent_classifier import classify_intent
from modules.entity_extractor import extract_entities
from modules.retrieval_engine import RetrievalEngine
import pandas as pd

# ------------------------------------------------------------
# Load config
# ------------------------------------------------------------
config = {}
with open("config.txt", "r") as f:
    for line in f:
        if "=" in line:
            key, value = line.strip().split("=")
            config[key] = value

URI = config["URI"]
USERNAME = config["USERNAME"]
PASSWORD = config["PASSWORD"]

# ------------------------------------------------------------
# Initialize Engines
# ------------------------------------------------------------
emb = EmbeddingsEngine(URI, USERNAME, PASSWORD)
retrieval = RetrievalEngine(URI, USERNAME, PASSWORD)

# ============================================================
# 1️⃣  TEST EMBEDDING PIPELINE (Model 1 + Model 2)
# ============================================================

print("\n============================")
print("=== EMBEDDINGS PIPELINE ===")
print("============================\n")

print("→ Loading hotels...")
df = emb.load_hotels()
print(df.head())

print("\n→ Generating embeddings (two models)...")
df = emb.generate_text_embeddings()
print(df[["hotel", "vec_1", "vec_2"]].head())

print("\n→ Storing embeddings in Neo4j...")
emb.store_text_embeddings(df)

print("\n→ Creating vector indexes (two models)...")
emb.create_vector_indexes()

print("\n→ Testing query embedding (model 1)...")
vec1 = emb.embed_query("clean hotels in Paris", model=1)
print("Model 1 vector length:", len(vec1))

print("\n→ Testing query embedding (model 2)...")
vec2 = emb.embed_query("clean hotels in Paris", model=2)
print("Model 2 vector length:", len(vec2))

print("\n→ Semantic search (model 1)...")
results_m1 = emb.hybrid_hotel_search("clean hotels in Paris", model=1, top_k=5)
print(results_m1)

print("\n→ Semantic search (model 2)...")
results_m2 = emb.hybrid_hotel_search("clean hotels in Paris", model=2, top_k=5)
print(results_m2)

# ============================================================
# 2️⃣ TEST INTENT → ENTITY → RETRIEVAL PIPELINE
# ============================================================

print("\n=============================================")
print("=== INTENT + ENTITY + KG RETRIEVAL TESTS ===")
print("=============================================\n")

test_queries = [
    "Find hotels in Cairo",
    "Show me hotels in Paris and London",
    "Show reviews for The Azure Tower and The Golden Oasis Hotel",
    "What do people say about The Azure Tower?",
    "Do I need a visa to Japan?",
    "Recommend safe hotels for women",
    "Recommend hotels for a couple in Paris",
    "Recommend hotels for female solo travellers aged 25-34",
    "What are the highest rated hotels in Dubai?",
    "Find very clean hotels with cleanliness above 9",
    "Show me the profile of The Azure Tower",
    "Which countries can Egyptians visit without a visa?",
    "Recommend hotels for 18-24 travellers",
]

for q in test_queries:
    print("\n--------------------------------------------")
    print("USER:", q)

    intent = classify_intent(q)
    entities = extract_entities(q)

    print("Intent:", intent)
    print("Entities:", entities)

    result = retrieval.dispatch(intent, entities)

    print("KG Result:", result)

# ------------------------------------------------------------
# Close connections
# ------------------------------------------------------------
retrieval.close()
emb.close()

print("\n=========== END OF COMBINED TEST ===========\n")
