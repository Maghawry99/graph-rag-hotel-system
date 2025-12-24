import re
import csv
import os
from collections import defaultdict

BASE_PATH = os.path.dirname(os.path.abspath(__file__))
HOTELS_CSV = os.path.join(BASE_PATH, "..", "..", "data", "hotels.csv")

city_list = set()
hotel_list = set()
country_list = set()

with open(HOTELS_CSV, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        city_list.add(row["city"].lower())
        hotel_list.add(row["hotel_name"].lower())
        country_list.add(row["country"].lower())

TRAVELLER_TYPES = ["solo", "couple", "family", "business"]
AGE_GROUPS = ["18-24", "25-34", "35-44", "45-54", "55+"]

def normalize(text):
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text)

def extract_entities(user_input):
    text = normalize(user_input)
    entities = defaultdict(list)

    for h in hotel_list:
        if h in text:
            entities["hotels"].append(h)

    for c in city_list:
        if c in text:
            entities["cities"].append(c)

    for c in country_list:
        if c in text:
            entities["countries"].append(c)

    for t in TRAVELLER_TYPES:
        if t in text:
            entities["traveller_types"].append(t)

    if any(w in text for w in ["woman", "women", "female"]):
        entities["genders"].append("female")
    if any(w in text for w in ["man", "male"]):
        entities["genders"].append("male")

    for age in AGE_GROUPS:
        if age in text:
            entities["age_groups"].append(age)

    range_match = re.search(r"(\d{2})\s*(?:-|to|–| )\s*(\d{2})", text)
    if range_match:
        low, high = range_match.groups()
        entities["age_groups"].append(f"{low}-{high}")

    single = re.search(r"\b(\d{2})\b", text)
    if single:
        age = int(single.group(1))
        if 18 <= age <= 24:
            entities["age_groups"].append("18-24")
        elif 25 <= age <= 34:
            entities["age_groups"].append("25-34")
        elif 35 <= age <= 44:
            entities["age_groups"].append("35-44")
        elif 45 <= age <= 54:
            entities["age_groups"].append("45-54")
        elif age >= 55:
            entities["age_groups"].append("55+")

    entities["raw_text"] = user_input
    return dict(entities)
