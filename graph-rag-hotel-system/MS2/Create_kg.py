import csv
import neo4j
from neo4j import GraphDatabase


config = {} 
with open("config.txt", "r") as f:
    for line in f:
        if "=" in line:
            key, value = line.strip().split("=")
            config[key] = value

URI = config["URI"]
USERNAME = config["USERNAME"]
PASSWORD = config["PASSWORD"]

driver = GraphDatabase.driver(URI, auth=(USERNAME, PASSWORD))



def run_query(tx, query, params=None):
    tx.run(query, params or {})

def load_csv(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def clear_database():
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")


def create_constraints():
    queries = [
        "CREATE CONSTRAINT IF NOT EXISTS FOR (t:Traveller) REQUIRE t.user_id IS UNIQUE",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (h:Hotel) REQUIRE h.hotel_id IS UNIQUE",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (r:Review) REQUIRE r.review_id IS UNIQUE",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (c:City) REQUIRE c.name IS UNIQUE",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Country) REQUIRE c.name IS UNIQUE"
    ]
    with driver.session() as session:
        for q in queries:
            session.run(q)


def insert_countries(users, hotels):
    country_set = set()

    for u in users:
        country_set.add(u["country"])

    for h in hotels:
        country_set.add(h["country"])

    with driver.session() as session:
        for c in country_set:
            session.run("""
                MERGE (:Country {name: $name})
            """, {"name": c})


def insert_cities(hotels):
    city_set = set()

    for h in hotels:
        city_set.add(h["city"])

    with driver.session() as session:
        for c in city_set:
            session.run("MERGE (:City {name:$name})", {"name": c})


def insert_travellers(users):
    with driver.session() as session:
        for u in users:
            session.run("""
                MERGE (t:Traveller {user_id:$id})
                SET t.age = $age,
                    t.type = $type,
                    t.gender = $gender
            """, {
                "id": u["user_id"],
                "age": u["age_group"],
                "type": u["traveller_type"],
                "gender": u["user_gender"]
            })


def insert_hotels(hotels):
    with driver.session() as session:
        for h in hotels:
            session.run("""
                MERGE (h:Hotel {hotel_id:$id})
                SET h.name = $name,
                    h.star_rating = $star,
                    h.cleanliness_base = $clean,
                    h.comfort_base = $comfort,
                    h.facilities_base = $fac
            """, {
                "id": h["hotel_id"],
                "name": h["hotel_name"],
                "star": float(h["star_rating"]),
                "clean": float(h["cleanliness_base"]),
                "comfort": float(h["comfort_base"]),
                "fac": float(h["facilities_base"])
            })



def insert_reviews(reviews):
    with driver.session() as session:
        for r in reviews:
            session.run("""
                MERGE (rev:Review {review_id:$id})
                SET rev.text = $text,
                    rev.date = $date,
                    rev.score_overall = toFloat($overall),
                    rev.score_cleanliness = toFloat($clean),
                    rev.score_comfort = toFloat($comfort),
                    rev.score_facilities = toFloat($fac),
                    rev.score_location = toFloat($loc),
                    rev.score_staff = toFloat($staff),
                    rev.score_value_for_money = toFloat($value)
            """, {
                "id": r["review_id"],
                "text": r["review_text"],
                "date": r["review_date"],
                "overall": r["score_overall"],
                "clean": r["score_cleanliness"],
                "comfort": r["score_comfort"],
                "fac": r["score_facilities"],
                "loc": r["score_location"],
                "staff": r["score_staff"],
                "value": r["score_value_for_money"]
            })

def compute_average_review_scores():
    with driver.session() as session:
        session.run("""
            MATCH (h:Hotel)
            OPTIONAL MATCH (h)<-[:REVIEWED]-(r:Review)
            WITH h, avg(r.score_overall) AS avg_score
            SET h.average_reviews_score = avg_score
        """)



def create_relationships(users, hotels, reviews, visa):

    with driver.session() as session:

        # Traveller -> Country
        for u in users:
            session.run("""
                MATCH (t:Traveller {user_id:$id})
                MATCH (c:Country {name:$country})
                MERGE (t)-[:FROM_COUNTRY]->(c)
            """, {"id": u["user_id"], "country": u["country"]})

        # Hotel -> City, City -> Country
        for h in hotels:
            session.run("""
                MATCH (h:Hotel {hotel_id:$id})
                MATCH (city:City {name:$city})
                MATCH (country:Country {name:$country})
                MERGE (h)-[:LOCATED_IN]->(city)
                MERGE (city)-[:LOCATED_IN]->(country)
            """, {
                "id": h["hotel_id"],
                "city": h["city"],
                "country": h["country"]
            })

        # Traveller -> Review & Review -> Hotel & Traveller -> STAYED_AT
        for r in reviews:
            session.run("""
                MATCH (t:Traveller {user_id:$user})
                MATCH (rev:Review {review_id:$review})
                MATCH (h:Hotel {hotel_id:$hotel})
                MERGE (t)-[:WROTE]->(rev)
                MERGE (rev)-[:REVIEWED]->(h)
                MERGE (t)-[:STAYED_AT]->(h)
            """, {
                "user": r["user_id"],
                "review": r["review_id"],
                "hotel": r["hotel_id"]
            })

        # Visa relationships Country -> NEEDS_VISA -> Country
        for v in visa:
            session.run("""
                MATCH (c1:Country {name:$from})
                MATCH (c2:Country {name:$to})
                MERGE (c1)-[r:NEEDS_VISA]->(c2)
                SET r.requires_visa = $requires,
                    r.visa_type = $visa_type
            """, {
                "from": v["from"],
                "to": v["to"],
                "requires": v["requires_visa"],   
                "visa_type": v["visa_type"]
            })



def main():

 
    users = load_csv("data/users.csv")
    hotels = load_csv("data/hotels.csv")
    reviews= load_csv("data/reviews.csv")
    visa = load_csv("data/visa.csv")
    
    

    print("Clearing DB")
    clear_database()
    create_constraints()

    print("Inserting nodes")
    insert_countries(users, hotels)
    insert_cities(hotels)
    insert_travellers(users)
    insert_hotels(hotels)
    insert_reviews(reviews)


    print("Creating relationships")
    create_relationships(users, hotels, reviews, visa)
    compute_average_review_scores()

    print("Knowledge Graph Created")

main()
driver.close()
