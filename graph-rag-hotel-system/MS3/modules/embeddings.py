import pandas as pd
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

class EmbeddingsEngine:

    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

        # Model 1 (384 dims)
        self.model_1 = SentenceTransformer("all-MiniLM-L6-v2")

        # Model 2 (768 dims)
        self.model_2 = SentenceTransformer("all-mpnet-base-v2")

    def close(self):
        self.driver.close()

    def load_hotels(self):
        cypher = """
        MATCH (h:Hotel)-[:LOCATED_IN]->(c:City)
        RETURN h.name AS hotel,
               c.name AS city,
               h.cleanliness_base AS clean,
               h.comfort_base AS comfort,
               h.facilities_base AS fac
        """
        with self.driver.session() as session:
            return pd.DataFrame([r.data() for r in session.run(cypher)])

    def generate_text_embeddings(self):
        df = self.load_hotels()
        tqdm.pandas()

        def text_repr(row):
            return (
                f"{row['hotel']} located in {row['city']}. "
                f"Cleanliness {row['clean']}. Comfort {row['comfort']}. "
                f"Facilities {row['fac']}."
            )

        df["vec_1"] = df.progress_apply(
            lambda r: self.model_1.encode(text_repr(r)).tolist(),
            axis=1
        )
        df["vec_2"] = df.progress_apply(
            lambda r: self.model_2.encode(text_repr(r)).tolist(),
            axis=1
        )
        return df

    def store_text_embeddings(self, df):
        with self.driver.session() as session:
            for _, row in df.iterrows():
                session.run(
                    """
                    MATCH (h:Hotel {name: $name})
                    SET h.text_emb_model1 = $v1,
                        h.text_emb_model2 = $v2
                    """,
                    {"name": row["hotel"], "v1": row["vec_1"], "v2": row["vec_2"]}
                )

    def create_vector_indexes(self):
        with self.driver.session() as session:

            session.run("""
            CREATE VECTOR INDEX hotel_vec_m1 IF NOT EXISTS
            FOR (h:Hotel)
            ON (h.text_emb_model1)
            OPTIONS {
                indexConfig: {
                    `vector.dimensions`: 384,
                    `vector.similarity_function`: "cosine"
                }
            }
            """)

            session.run("""
            CREATE VECTOR INDEX hotel_vec_m2 IF NOT EXISTS
            FOR (h:Hotel)
            ON (h.text_emb_model2)
            OPTIONS {
                indexConfig: {
                    `vector.dimensions`: 768,
                    `vector.similarity_function`: "cosine"
                }
            }
            """)

    def embed_query(self, text, model=1):
        if model == 1:
            return self.model_1.encode(text).tolist()
        else:
            return self.model_2.encode(text).tolist()

    def hybrid_hotel_search(self, text, model=1, top_k=5):
        vec = self.embed_query(text, model)

        index_name = "hotel_vec_m1" if model == 1 else "hotel_vec_m2"

        cypher = f"""
        CALL db.index.vector.queryNodes('{index_name}', $k, $vec)
        YIELD node, score
        OPTIONAL MATCH (node)-[:LOCATED_IN]->(c:City)
        RETURN node.name AS hotel, c.name AS city, score
        """

        with self.driver.session() as session:
            rows = session.run(cypher, {"k": top_k, "vec": vec})
            return [r.data() for r in rows]
