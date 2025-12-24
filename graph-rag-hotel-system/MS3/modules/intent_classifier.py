import re
from modules.entity_extractor import extract_entities

ATTRIBUTE_KEYWORDS = {
    "clean": "cleanliness",
    "cleanliness": "cleanliness",
    "comfortable": "comfort",
    "comfort": "comfort",
    "luxury": "luxury",
    "cheap": "budget",
    "budget": "budget",
    "facilities": "facilities",
    "amenities": "facilities"
}

def extract_numeric(text):
    m = re.search(r"(above|over|greater than|>|>=)?\s*(\d+(\.\d+)?)", text)
    return float(m.group(2)) if m else None

def find_attributes(text):
    found = []
    for word, mapped in ATTRIBUTE_KEYWORDS.items():
        if word in text:
            found.append(mapped)
    return list(set(found))

def classify_intent(text):
    text = text.lower().strip()
    entities = extract_entities(text)

    hotels = entities.get("hotels", [])
    attrs = find_attributes(text)
    numeric = extract_numeric(text)

    # Reviews for multiple hotels
    if len(hotels) > 1 and any(w in text for w in ["review", "reviews", "people say"]):
        return [("reviews_for_multiple_hotels", None)]

    # Single hotel reviews
    if len(hotels) == 1 and any(w in text for w in ["review", "reviews", "people say"]):
        return [("reviews_for_hotel", None)]

    # Review-based filtering
    if "review" in text or "reviews" in text:
        return [("filter_with_reviews", None)]

    # Hotel profile lookup
    if any(w in text for w in ["profile", "details", "information"]):
        return [("hotel_profile", None)]

    # Visa requirements
    if "visa" in text:
        if "without" in text:
            return [("countries_without_visa", None)]
        return [("visa_requirement", None)]

    # Safe hotels for women
    if "safe" in text and ("women" in text or "female" in text):
        return [("recommend_safe_hotels_for_women", None)]

    # Age-based recommendation
    if entities.get("age_groups"):
        return [("recommend_based_on_age_group", None)]

    # Recommendation by traveller type
    if "recommend" in text and "hotel" in text:
        return [("recommend_based_on_type", None)]

    # Semantic search (no city mentioned)
    semantic_words = [
        "romantic", "modern", "quiet", "beautiful", "cozy",
        "nice", "affordable", "amazing", "highly rated"
    ]
    if any(w in text for w in semantic_words) and not entities.get("cities"):
        return [("semantic_hotel_search", None)]

    # Multi-attribute filtering
    if len(attrs) >= 2:
        return [("multi_attribute_filtering", attrs)]

    # Single attribute + numeric threshold
    if len(attrs) == 1 and numeric is not None:
        return [("search_hotels_by_attribute", (attrs[0], numeric))]

    # Single attribute only
    if len(attrs) == 1:
        return [("search_hotels_by_attribute", attrs[0])]

    # Hotels in multiple cities
    if "hotel" in text and (" and " in text or " or " in text):
        return [("search_hotels_by_multiple_cities", None)]


    # Hotels in a single city
    if "hotel" in text and " in " in text:
        return [("search_hotels_by_city", None)]

    # Highest-rated hotels in a city
    if "highest rated" in text:
        return [("highest_rated_in_city", None)]

    return [("unknown_intent", None)]
