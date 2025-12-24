# test_llm.py

import time
from modules.embeddings import EmbeddingsEngine
from modules.intent_classifier import classify_intent
from modules.entity_extractor import extract_entities
from modules.retrieval_engine import RetrievalEngine
from modules.llm_manager import LLMManager
from modules.prompt_builder import PromptBuilder
from modules.llm_comparison_engine import ComparisonEngine


# -------------------------------------------------------------------
# Load config

config = {}
with open("C:/Users/Ali/Downloads/MS3 Code (1)/MS3 Code/config.txt", "r") as f:
    for line in f:
        if "=" in line:
            key, value = line.strip().split("=", maxsplit=1)
            config[key] = value

URI = config["URI"]
USERNAME = config["USERNAME"]
PASSWORD = config["PASSWORD"]

HF_TOKEN = config.get("TOKEN", None)

if not HF_TOKEN:
    raise ValueError("Missing HF TOKEN in config.txt — required for API-only models.")


# -------------------------------------------------------------------
# Init core engines

emb = EmbeddingsEngine(URI, USERNAME, PASSWORD)
retrieval = RetrievalEngine(URI, USERNAME, PASSWORD)
comparison = ComparisonEngine()

# Three free HF models
models_to_load = {
    "gemma": "google/gemma-2-2b-it",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.2",
    "llama": "meta-llama/Meta-Llama-3-8B-Instruct",
}

llms = {}
for name, model_name in models_to_load.items():
    print(f"\n[INIT] Using HF Inference API model: {name} -> {model_name}")
    llms[name] = LLMManager(model_name, hf_token=HF_TOKEN)

# Short persona for fewer tokens
prompt_builder = PromptBuilder(
    persona="a hotel travel assistant"
)


# -------------------------------------------------------------------
# Embeddings pipeline (offline step, but kept here for completeness)

print("\n=== EMBEDDINGS PIPELINE ===\n")

df_hotels = emb.load_hotels()
print("\nLoaded hotels:")
print(df_hotels.head())

df_hotels = emb.generate_text_embeddings()
print("\nExample embedding vectors:")
print(df_hotels[["hotel", "vec_1", "vec_2"]].head())

emb.store_text_embeddings(df_hotels)
emb.create_vector_indexes()


# -------------------------------------------------------------------
# Helpers

def estimate_token_count(*texts: str) -> int:
    """Rough token estimator (~0.75 tokens per word)."""
    total_words = 0
    for t in texts:
        if not t:
            continue
        total_words += len(t.split())
    return int(total_words * 0.75)


def format_kg_context_for_llm(kg_ctx: dict) -> str:
    """
    Compact, LLM-friendly KG context string with both
    baseline and embedding results to minimize tokens.
    """
    lines = []

    baseline = kg_ctx.get("baseline_results", [])
    for entry in baseline:
        intent = entry.get("intent")
        params = entry.get("params_used", {})
        city = params.get("city") or params.get("cities")
        lines.append(f"[BASELINE] intent={intent}, city={city}")

        for r in entry.get("results", []):
            hotel_name = r.get("hotel_name")
            stars = r.get("stars")
            clean = r.get("cleanliness")
            comfort = r.get("comfort")
            fac = r.get("facilities")

            if hotel_name is None:
                continue

            line_parts = [f"- {hotel_name}"]
            if stars is not None:
                line_parts.append(f"stars={stars}")
            if clean is not None:
                line_parts.append(f"clean={clean:.1f}")
            if comfort is not None:
                line_parts.append(f"comfort={comfort:.1f}")
            if fac is not None:
                line_parts.append(f"fac={fac:.1f}")

            lines.append(" | ".join(line_parts))

    emb = kg_ctx.get("embedding_results", [])
    if emb:
        lines.append("[EMBEDDINGS] semantic_matches (top 3):")
        for e in emb[:3]:  # keep only top 3 for token savings
            hotel = e.get("hotel")
            city = e.get("city")
            score = e.get("score", 0.0)
            if hotel:
                lines.append(f"- {hotel} ({city}) | score={score:.3f}")

    if not lines:
        return "NO_MATCHING_RESULTS"

    return "\n".join(lines)


# -------------------------------------------------------------------
# Test queries

test_queries = [
    "Find hotels in Cairo",
    # uncomment more queries when needed:
    # "Show me hotels in Paris and London",
    # "Show reviews for The Azure Tower and The Golden Oasis Hotel",
    # "What do people say about The Azure Tower?",
    # "Do I need a visa to Japan?",
    # "Recommend safe hotels for women",
    # "Recommend hotels for a couple in Paris",
    # "Recommend hotels for female solo travellers aged 25-34",
    # "What are the highest rated hotels in Dubai?",
    # "Find very clean hotels with cleanliness above 9",
    # "Show me the profile of The Azure Tower",
    # "Which countries can Egyptians visit without a visa?",
    # "Recommend hotels for 18-24 travellers",
]

experiments = [
    ("baseline_only", None),
    ("hybrid_model1", 1),
    ("hybrid_model2", 2),
]

print("\nLLM TEST\n")

for q in test_queries:

    print("\n--------------------------------------------")
    print("USER QUERY:", q)

    intent = classify_intent(q)
    entities = extract_entities(q)

    print("Intent:", intent)
    print("Entities:", entities)

    baseline = retrieval.dispatch(intent, entities)

    for experiment, emb_model in experiments:
        print(f"\nExperiment: {experiment}\n")

        if emb_model is None:
            emb_results = []
        else:
            emb_results = emb.hybrid_hotel_search(q, model=emb_model, top_k=3)

        unified_context = {
            "baseline_results": baseline,
            "embedding_results": emb_results,
        }

        print("\nUnified KG Context")
        print(unified_context)

        context_str = format_kg_context_for_llm(unified_context)
        print("\nUnified KG Context (Less Tokens)")
        print(context_str)

        system_prompt, user_prompt = prompt_builder.build(
            user_query=q,
            context=context_str,
            task_instruction="Answer using only this KG context.",
        )

        for name, model in llms.items():

            print(f"\nMODEL OUTPUT ({name.upper()} | {experiment})")
            start_time = time.time()

            output = model.generate(
                system_prompt,
                user_prompt,
                max_new_tokens=96,
            )

            elapsed = time.time() - start_time
            print(output)

            approx_tokens = estimate_token_count(system_prompt, user_prompt, output)

            comparison.evaluate(
                model_name=f"{name}_{experiment}",
                kg_context=unified_context,
                llm_output=output,
                runtime=elapsed,
                tokens=approx_tokens,
            )

comparison.summary()

retrieval.close()
emb.close()