from neo4j import GraphDatabase
from modules.query_library import QUERY_TEMPLATES
from modules.embeddings import EmbeddingsEngine

class RetrievalEngine:

    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.embed_engine = EmbeddingsEngine(uri, user, password)

    def close(self):
        self.driver.close()

    def run_query(self, cypher, params):
        with self.driver.session() as session:
            return [record.data() for record in session.run(cypher, params)]

    def dispatch(self, intents, entities):
        intent_name, intent_value = intents[0]

        if intent_name == "semantic_hotel_search":
            query = entities.get("raw_text", "")
            return [{
                "intent": intent_name,
                "results": self.embed_engine.hybrid_hotel_search(query, top_k=5)
            }]

        if intent_name not in QUERY_TEMPLATES:
            return [{"error": f"Unsupported intent: {intent_name}"}]

        cypher = QUERY_TEMPLATES[intent_name]
        params = self.build_params(intent_name, intent_value, entities)
        results = self.run_query(cypher, params)

        return [{
            "intent": intent_name,
            "query_used": intent_name,
            "params_used": params,
            "results": results
        }]

    def build_params(self, intent_name, intent_value, entities):
        params = {}

        if entities.get("cities"):
            params["city"] = entities["cities"][0]
            params["cities"] = entities["cities"]

        if entities.get("hotels"):
            params["hotel"] = entities["hotels"][0]
            params["hotels"] = entities["hotels"]

        if entities.get("countries"):
            c = entities["countries"][0]
            params["destination"] = c

        if entities.get("traveller_types"):
            params["traveller_type"] = entities["traveller_types"][0]

        if entities.get("genders"):
            params["genders"] = entities["genders"]

        if entities.get("age_groups"):
            params["age_group"] = entities["age_groups"][0]

        if intent_name == "search_hotels_by_attribute":
            if isinstance(intent_value, tuple):
                attr, num = intent_value
                params["attribute"] = attr
                params["min_cleanliness"] = num
            else:
                params["attribute"] = intent_value

        if intent_name == "search_hotels_by_attribute":
            params.setdefault("min_cleanliness", 8.0)

        if intent_name == "multi_attribute_filtering":
            params.setdefault("min_clean", 8.0)
            params.setdefault("min_comfort", 8.0)
            params.setdefault("min_facilities", 8.0)

        params.setdefault("home_country", "Egypt")
        return params
