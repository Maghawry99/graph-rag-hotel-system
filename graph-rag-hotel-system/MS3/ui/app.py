import os
import sys
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

# ----------------------------
# Path setup (must happen before importing your modules)
# ----------------------------
current_file = Path(__file__).resolve()
current_dir = current_file.parent          # MS3/ui
parent_dir = current_dir.parent            # MS3
grandparent_dir = parent_dir.parent        # project root: MS3 Code

sys.path.insert(0, str(parent_dir))
sys.path.insert(0, str(grandparent_dir))
sys.path.insert(0, str(Path.cwd()))

# ----------------------------
# Third-party imports
# ----------------------------
import streamlit as st
import pandas as pd
from huggingface_hub import InferenceClient

# ----------------------------
# Project modules
# ----------------------------
from modules.retrieval_engine import RetrievalEngine
from modules.llm_manager import LLMManager
from modules.intent_classifier import classify_intent
from modules.entity_extractor import extract_entities
from modules.query_library import QUERY_TEMPLATES

try:
    from modules.prompt_builder import PromptBuilder
    HAS_PROMPT_BUILDER = True
except Exception:
    HAS_PROMPT_BUILDER = False


# ----------------------------
# Helpers
# ----------------------------
def _safe_json(obj: Any) -> str:
    try:
        return json.dumps(obj, indent=2, ensure_ascii=False, default=str)
    except Exception:
        return str(obj)


def _as_dataframe(records: List[Dict[str, Any]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    norm = []
    for r in records:
        row = {}
        for k, v in r.items():
            row[k] = _safe_json(v) if isinstance(v, (dict, list)) else v
        norm.append(row)
    return pd.DataFrame(norm)


def _load_config_file() -> Dict[str, str]:
    """
    Search for config.txt up the tree to project root.
    Expected keys: URI, USERNAME, PASSWORD
    """
    search_dirs = [
        Path.cwd(),
        current_dir,        # ui/
        parent_dir,         # MS3/
        grandparent_dir,    # project root (MS3 Code)
    ]

    for d in search_dirs:
        p = d / "config.txt"
        if p.exists():
            cfg: Dict[str, str] = {}
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    cfg[k.strip()] = v.strip()
            cfg["_CONFIG_PATH"] = str(p)
            return cfg
    return {}


def _get_cfg(key: str, default: str = "") -> str:
    """
    Order:
    1) Streamlit secrets
    2) environment variables
    3) config.txt (searched up to project root)
    """
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass

    env_val = os.getenv(key, "")
    if env_val:
        return env_val

    if not hasattr(_get_cfg, "_config"):
        _get_cfg._config = _load_config_file()

    return _get_cfg._config.get(key, default)


def _get_config_path() -> str:
    if not hasattr(_get_cfg, "_config"):
        _get_cfg._config = _load_config_file()
    return _get_cfg._config.get("_CONFIG_PATH", "NOT FOUND")


def _get_intent_and_entities(user_query: str) -> Tuple[List[Tuple[str, Any]], Dict[str, Any]]:
    intents = classify_intent(user_query) or []
    entities = extract_entities(user_query) or {}
    return intents, entities


def _normalize_embedding_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    EmbeddingsEngine.hybrid_hotel_search returns:
      {"hotel": ..., "city": ..., "score": ...}

    Normalize for consistent UI:
      {"hotel_name": ..., "city": ..., "similarity_score": ...}
    """
    out: List[Dict[str, Any]] = []
    for r in records or []:
        out.append({
            "hotel_name": r.get("hotel") or r.get("hotel_name") or r.get("name") or "",
            "city": r.get("city") or "",
            "similarity_score": r.get("score") if "score" in r else r.get("similarity_score"),
        })
    return out


def _build_prompts(task_type: str, user_query: str, kg_context: str) -> Tuple[str, str]:
    persona = "a helpful hotel travel assistant"
    task_instruction = (
        f"Task type: {task_type}. "
        "Answer the user using ONLY the provided KG context. "
        "If the context is empty or insufficient, say that no matching items were found in the KG."
    )

    if HAS_PROMPT_BUILDER:
        pb = PromptBuilder(persona=persona)
        system_prompt, user_prompt = pb.build(
            user_query=user_query,
            context=kg_context,
            task_instruction=task_instruction
        )
        return system_prompt, user_prompt

    system_prompt = f"""
You are {persona}.

You must answer using ONLY the following knowledge graph (KG) context.
If the KG context is empty or contains empty results, clearly say that no matching items were found.

### KG CONTEXT
{kg_context}

### TASK
{task_instruction}
""".strip()

    return system_prompt, user_query.strip()


def _verify_hf_token(model_name: str, hf_token: str) -> Tuple[bool, str]:
    if not hf_token or not hf_token.strip():
        return False, "Token is empty."

    client = InferenceClient(model=model_name, token=hf_token.strip())
    test_prompt = "hi"

    try:
        _ = client.chat_completion(
            messages=[{"role": "user", "content": test_prompt}],
            max_tokens=1,
            temperature=0.0,
        )
        return True, "Token verified (chat endpoint)."
    except Exception as e_chat:
        try:
            _ = client.text_generation(test_prompt, max_new_tokens=1)
            return True, "Token verified (text-generation endpoint)."
        except Exception as e_text:
            return False, f"Verification failed. chat_completion: {e_chat} | text_generation: {e_text}"


# ----------------------------
# Cached resources
# ----------------------------
@st.cache_resource(show_spinner=False)
def get_retrieval_engine() -> RetrievalEngine:
    uri = _get_cfg("NEO4J_URI") or _get_cfg("URI")
    user = _get_cfg("NEO4J_USER") or _get_cfg("USERNAME")
    password = _get_cfg("NEO4J_PASSWORD") or _get_cfg("PASSWORD")

    if not uri or not user or not password:
        raise RuntimeError(
            "Missing Neo4j config. Provide URI/USERNAME/PASSWORD via st.secrets, env vars, or config.txt."
        )
    return RetrievalEngine(uri=uri, user=user, password=password)


@st.cache_resource(show_spinner=False)
def get_llm_manager(hf_token: str, model_name: str) -> LLMManager:
    if not hf_token or not hf_token.strip():
        raise RuntimeError("HuggingFace token is required.")
    return LLMManager(model_name=model_name, hf_token=hf_token.strip())


# ----------------------------
# Embeddings initialization & checks (aligned with test_llm.py)
# ----------------------------
def _vector_indexes_present(retrieval_engine: RetrievalEngine) -> Tuple[bool, List[str]]:
    cypher = """
    SHOW INDEXES YIELD name, type
    WHERE type = 'VECTOR'
    RETURN collect(name) AS names
    """
    try:
        rows = retrieval_engine.run_query(cypher, {})
        names = rows[0].get("names", []) if rows else []
        missing = []
        if "hotel_vec_m1" not in names:
            missing.append("hotel_vec_m1")
        if "hotel_vec_m2" not in names:
            missing.append("hotel_vec_m2")
        return (len(missing) == 0), missing
    except Exception:
        return False, ["hotel_vec_m1", "hotel_vec_m2"]


def _initialize_embeddings(retrieval_engine: RetrievalEngine) -> None:
    emb = retrieval_engine.embed_engine
    df = emb.generate_text_embeddings()
    emb.store_text_embeddings(df)
    emb.create_vector_indexes()


# ----------------------------
# NEW: KG enrichment to eliminate N/A and ensure correct data
# ----------------------------
def _normalize_display_value(v: Any, fallback: str = "Unknown") -> str:
    """
    Ensures we never show 'N/A'. If missing/blank, return a human-safe fallback.
    """
    if v is None:
        return fallback
    s = str(v).strip()
    if not s or s.lower() == "n/a":
        return fallback
    return s


def _fetch_hotel_details(retrieval_engine: RetrievalEngine, hotel_names: List[str]) -> Dict[str, Dict[str, Any]]:
    """
    Fetch city + stars + base scores for hotels by name (case-insensitive match).
    Returns dict keyed by lower(hotel_name).
    """
    if not hotel_names:
        return {}

    # De-dupe + remove empties
    cleaned = []
    seen = set()
    for h in hotel_names:
        if not h:
            continue
        key = h.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(h.strip())

    cypher = """
    UNWIND $names AS nm
    MATCH (h:Hotel)
    WHERE toLower(h.name) = toLower(nm)
    OPTIONAL MATCH (h)-[:LOCATED_IN]->(c:City)
    RETURN toLower(h.name) AS key,
           h.name AS hotel_name,
           c.name AS city,
           h.star_rating AS stars,
           h.cleanliness_base AS cleanliness,
           h.comfort_base AS comfort,
           h.facilities_base AS facilities
    """
    rows = retrieval_engine.run_query(cypher, {"names": cleaned})
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        k = r.get("key")
        if k:
            out[k] = r
    return out


def _fill_missing_fields(
    retrieval_engine: RetrievalEngine,
    records: List[Dict[str, Any]],
    entities: Dict[str, Any],
    baseline_block: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Ensures every record used for display has:
      - hotel_name
      - city
      - stars
    without ever showing 'N/A'.

    Strategy:
      1) If city missing:
         - use record city if present
         - else use baseline params city
         - else use entities city
         - else lookup from KG by hotel_name
      2) If stars missing:
         - lookup from KG by hotel_name
      3) Also fill cleanliness/comfort/facilities when available (useful for LLM and UI)
    """
    # baseline city hint (if available)
    baseline_city_hint = None
    for blk in baseline_block or []:
        if isinstance(blk, dict):
            p = blk.get("params_used") or {}
            if isinstance(p, dict) and p.get("city"):
                baseline_city_hint = p.get("city")
                break

    entity_city_hint = None
    if isinstance(entities, dict) and entities.get("cities"):
        entity_city_hint = entities["cities"][0]

    # collect names for KG lookup
    hotel_names = [r.get("hotel_name", "") for r in records if isinstance(r, dict)]
    details = _fetch_hotel_details(retrieval_engine, hotel_names)

    out = []
    for r in records:
        if not isinstance(r, dict):
            continue

        name = (r.get("hotel_name") or "").strip()
        key = name.lower()

        d = details.get(key, {})

        # city resolution
        city = r.get("city")
        if not city:
            city = d.get("city")
        if not city:
            city = baseline_city_hint
        if not city:
            city = entity_city_hint

        # stars resolution
        stars = r.get("stars")
        if stars is None:
            stars = r.get("star_rating")
        if stars is None:
            stars = d.get("stars")

        # base scores (optional enrichment)
        cleanliness = r.get("cleanliness")
        comfort = r.get("comfort")
        facilities = r.get("facilities")

        if cleanliness is None and d.get("cleanliness") is not None:
            cleanliness = d.get("cleanliness")
        if comfort is None and d.get("comfort") is not None:
            comfort = d.get("comfort")
        if facilities is None and d.get("facilities") is not None:
            facilities = d.get("facilities")

        # write back with safe values
        rr = dict(r)
        rr["hotel_name"] = _normalize_display_value(name, fallback="Unknown Hotel")
        rr["city"] = _normalize_display_value(city, fallback="Unknown City")
        rr["stars"] = stars if stars is not None else "Unknown"

        # keep enriched scores if present
        if cleanliness is not None:
            rr["cleanliness"] = cleanliness
        if comfort is not None:
            rr["comfort"] = comfort
        if facilities is not None:
            rr["facilities"] = facilities

        out.append(rr)

    return out


def _dedupe_by_hotel_city(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for r in records:
        hn = (r.get("hotel_name") or "").strip().lower()
        ct = (r.get("city") or "").strip().lower()
        k = (hn, ct)
        if not hn:
            continue
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


# ----------------------------
# UI
# ----------------------------
st.set_page_config(page_title="Graph-RAG Chatbot", layout="wide")
st.title("Graph-RAG Chatbot (KG + LLM)")

if "hf_token_status" not in st.session_state:
    st.session_state.hf_token_status = {"ok": False, "msg": "Not verified yet.", "model": None}

with st.sidebar:
    st.header("Configuration")

    st.caption(f"Config loaded from: {_get_config_path()}")

    task_type = st.selectbox(
        "Task Type",
        options=["Hotel Recommendation", "Q&A", "General"],
        index=0
    )

    retrieval_mode = st.selectbox(
        "Retrieval Method",
        options=["Baseline (Cypher)", "Embeddings", "Hybrid (Both)"],
        index=0,
        help="Baseline = Cypher templates. Embeddings = vector search. Hybrid = combine both."
    )

    st.divider()
    st.header("LLM Settings")

    selected_model = st.selectbox(
        "Model",
        options=[
            "google/gemma-2-2b-it",
            "mistralai/Mistral-7B-Instruct-v0.2",
            "meta-llama/Meta-Llama-3-8B-Instruct",
        ],
        index=0
    )

    hf_token = st.text_input(
        "HuggingFace Token",
        type="password",
        placeholder="hf_...",
        help="Paste your Hugging Face access token (starts with hf_)."
    )

    colA, colB = st.columns([1, 1])
    with colA:
        if st.button("Verify token"):
            with st.spinner("Verifying token..."):
                ok, msg = _verify_hf_token(selected_model, hf_token)
                st.session_state.hf_token_status = {"ok": ok, "msg": msg, "model": selected_model}
    with colB:
        if st.button("Clear status"):
            st.session_state.hf_token_status = {"ok": False, "msg": "Not verified yet.", "model": None}

    status = st.session_state.hf_token_status
    if status["ok"]:
        st.success(f"Verified for model: {status['model']}\n\n{status['msg']}")
    else:
        st.warning(f"Status: {status['msg']}")

    st.divider()
    st.header("Embeddings Setup (One-time)")
    st.caption("Embeddings/Hybrid require vector indexes (hotel_vec_m1, hotel_vec_m2).")

    try:
        re = get_retrieval_engine()
        ok_vec, missing = _vector_indexes_present(re)
        if ok_vec:
            st.success("Vector indexes are present. Embeddings should work.")
        else:
            st.warning(f"Missing vector indexes: {', '.join(missing)}")
            if st.button("Initialize embeddings + create indexes"):
                with st.spinner("Generating embeddings and creating vector indexes..."):
                    _initialize_embeddings(re)
                st.success("Embeddings initialized. Reload and try Embeddings/Hybrid again.")
                st.cache_resource.clear()
    except Exception as e:
        st.error(f"Neo4j not ready: {e}")

    st.divider()
    st.header("Display Options")
    show_cypher = st.checkbox("Show Cypher query text", value=True)
    show_params = st.checkbox("Show query params", value=True)
    show_raw_context = st.checkbox("Show raw KG data", value=True)
    show_recs = st.checkbox("Show recommendations", value=True)


user_query = st.chat_input("Ask about hotels, reviews, or visa requirements...")

if user_query:
    st.chat_message("user").write(user_query)

    status = st.session_state.hf_token_status
    if not status.get("ok") or status.get("model") != selected_model:
        st.error("Please click 'Verify token' in the sidebar for the selected model before running queries.")
        st.stop()

    with st.spinner("Processing..."):
        intents, entities = _get_intent_and_entities(user_query)

        st.subheader("Intent & Entities")
        c1, c2 = st.columns(2)
        with c1:
            intent_str = intents[0][0] if intents else "unknown_intent"
            st.info(f"Intent: {intent_str}")
        with c2:
            st.info(f"Entities: {_safe_json(entities)[:250]}")

        retrieval_engine = get_retrieval_engine()

        baseline_block: List[Dict[str, Any]] = []
        embedding_block: List[Dict[str, Any]] = []

        # Baseline
        if retrieval_mode in ("Baseline (Cypher)", "Hybrid (Both)"):
            try:
                baseline_block = retrieval_engine.dispatch(intents, entities) or []
            except Exception as e:
                baseline_block = [{"error": f"Baseline retrieval error: {e}"}]

        # Embeddings (aligned to test_llm.py)
        if retrieval_mode in ("Embeddings", "Hybrid (Both)"):
            try:
                ok_vec, missing = _vector_indexes_present(retrieval_engine)
                if not ok_vec:
                    raise RuntimeError(
                        f"Vector indexes missing: {missing}. Click 'Initialize embeddings + create indexes' in the sidebar."
                    )

                query_text = entities.get("raw_text", user_query)
                emb_raw = retrieval_engine.embed_engine.hybrid_hotel_search(query_text, model=1, top_k=3)
                emb_norm = _normalize_embedding_records(emb_raw)

                embedding_block = [{
                    "intent": "semantic_hotel_search",
                    "query_used": "db.index.vector.queryNodes(hotel_vec_m1)",
                    "params_used": {"raw_text": query_text, "top_k": 3, "model": 1},
                    "results": emb_norm,
                }]
            except Exception as e:
                embedding_block = [{"error": f"Embedding retrieval error: {e}"}]

        # Unified KG context (for LLM)
        kg_context_obj = {
            "baseline_results": baseline_block,
            "embedding_results": embedding_block,
            "retrieval_mode": retrieval_mode,
            "intent": intent_str,
            "entities": entities,
        }

        # Display KG context
        if show_raw_context:
            st.subheader("Knowledge Graph Context")

            if baseline_block:
                with st.expander("Baseline (Cypher) Retrieval", expanded=(retrieval_mode == "Baseline (Cypher)")):
                    for item in baseline_block:
                        if "error" in item:
                            st.error(item["error"])
                            continue

                        st.markdown(f"**Intent:** `{item.get('intent', 'unknown')}`")

                        if show_cypher:
                            q_key = item.get("query_used")
                            if q_key and q_key in QUERY_TEMPLATES:
                                st.code(QUERY_TEMPLATES[q_key].strip(), language="cypher")
                            elif q_key:
                                st.code(str(q_key), language="text")

                        if show_params and item.get("params_used"):
                            st.code(_safe_json(item["params_used"]), language="json")

                        results = item.get("results", [])
                        if results:
                            st.dataframe(_as_dataframe(results), width="stretch")
                        else:
                            st.write("No results found.")

            if embedding_block:
                with st.expander("Embeddings (Vector) Retrieval", expanded=(retrieval_mode == "Embeddings")):
                    for item in embedding_block:
                        if "error" in item:
                            st.error(item["error"])
                            continue

                        st.markdown(f"**Intent:** `{item.get('intent', 'semantic_hotel_search')}`")

                        if show_params and item.get("params_used"):
                            st.code(_safe_json(item["params_used"]), language="json")

                        results = item.get("results", [])
                        if results:
                            st.dataframe(_as_dataframe(results), width="stretch")
                        else:
                            st.write("No results found.")

        # Recommendations (NO N/A + always correct data)
        if show_recs:
            st.subheader("Top Recommendations")
            combined: List[Dict[str, Any]] = []

            for blk in (baseline_block or []):
                if isinstance(blk, dict):
                    combined.extend([r for r in (blk.get("results") or []) if isinstance(r, dict)])

            for blk in (embedding_block or []):
                if isinstance(blk, dict):
                    combined.extend([r for r in (blk.get("results") or []) if isinstance(r, dict)])

            # Keep only records with hotel_name
            combined = [r for r in combined if r.get("hotel_name")]

            # Enrich + fill missing fields so we never show N/A
            combined = _fill_missing_fields(
                retrieval_engine=retrieval_engine,
                records=combined,
                entities=entities,
                baseline_block=baseline_block,
            )
            combined = _dedupe_by_hotel_city(combined)

            if combined:
                for i, item in enumerate(combined[:5], 1):
                    hotel = _normalize_display_value(item.get("hotel_name"), fallback="Unknown Hotel")
                    city = _normalize_display_value(item.get("city"), fallback="Unknown City")

                    # stars may be numeric; if missing will be "Unknown"
                    stars_val = item.get("stars", "Unknown")
                    stars = _normalize_display_value(stars_val, fallback="Unknown")

                    sim = item.get("similarity_score", None)
                    st.write(f"**{i}. {hotel}** — {city}")

                    meta = [f"Stars: {stars}"]
                    if sim is not None:
                        meta.append(f"Similarity: {sim}")
                    st.caption(" | ".join(meta))
            else:
                st.write("No recommendations found from the selected retrieval method.")

        # LLM Answer grounded on KG context
        st.subheader("LLM Answer")
        kg_context_str = _safe_json(kg_context_obj)

        system_prompt, user_prompt_for_llm = _build_prompts(
            task_type=task_type,
            user_query=user_query,
            kg_context=kg_context_str
        )

        llm_manager = get_llm_manager(hf_token, model_name=selected_model)

        try:
            answer = llm_manager.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt_for_llm,
                max_new_tokens=256
            )
        except Exception as e:
            answer = f"LLM generation failed: {e}"

        st.chat_message("assistant").write(answer)
