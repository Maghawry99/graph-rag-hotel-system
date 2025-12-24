QUERY_TEMPLATES = {

    # 1. Search hotels by city
    "search_hotels_by_city": """
        MATCH (h:Hotel)-[:LOCATED_IN]->(c:City)
        WHERE toLower(c.name) = toLower($city)
        RETURN h.name AS hotel_name,
               h.star_rating AS stars,
               h.cleanliness_base AS cleanliness,
               h.comfort_base AS comfort,
               h.facilities_base AS facilities
        ORDER BY stars DESC
        LIMIT 3
    """,

    # 2. Search hotels by multiple cities
    "search_hotels_by_multiple_cities": """
        MATCH (h:Hotel)-[:LOCATED_IN]->(c:City)
        WHERE toLower(c.name) IN $cities
        RETURN h.name AS hotel_name,
               c.name AS city,
               h.star_rating AS stars
        ORDER BY stars DESC
        LIMIT 3
    """,

    # 3. Reviews for a single hotel
    "reviews_for_hotel": """
        MATCH (h:Hotel)
        WHERE toLower(h.name) CONTAINS toLower($hotel)
        MATCH (h)<-[:REVIEWED]-(r:Review)
        RETURN h.name AS hotel_name,
               r.text AS review_text,
               r.score_overall AS score
        ORDER BY score DESC
        LIMIT 3
    """,

    # 4. Reviews for multiple hotels
    "reviews_for_multiple_hotels": """
        MATCH (h:Hotel)
        WHERE toLower(h.name) IN $hotels

        CALL {
            WITH h
            MATCH (h)<-[:REVIEWED]-(r:Review)
            RETURN r.text AS review_text,
                r.score_overall AS score
            ORDER BY score DESC
            LIMIT 3
        }

        RETURN h.name AS hotel_name,
            review_text,
            score
        ORDER BY hotel_name, score DESC
    """,

    # 5. Visa requirement
    "visa_requirement": """
        MATCH (dest:Country)
        WHERE toLower(dest.name) = toLower($destination)
        OPTIONAL MATCH (home:Country)
        WHERE toLower(home.name) = toLower($home_country)
        OPTIONAL MATCH (home)-[v:NEEDS_VISA]->(dest)
        RETURN dest.name AS destination,
               COALESCE(v.requires_visa, "No") AS requires_visa,
               v.visa_type AS visa_type
        LIMIT 1
    """,

    # 6. Recommend safe hotels for women
    "recommend_safe_hotels_for_women": """
        MATCH (h:Hotel)
        RETURN h.name AS hotel_name,
               h.cleanliness_base AS cleanliness,
               h.comfort_base AS comfort,
               h.facilities_base AS facilities,
               (h.cleanliness_base + h.comfort_base + h.facilities_base) AS score
        ORDER BY score DESC
        LIMIT 3
    """,

    # 7. Recommend hotels for a traveller type in a city
    "recommend_based_on_type": """
        MATCH (h:Hotel)-[:LOCATED_IN]->(c:City)
        WHERE toLower(c.name) = toLower($city)
        OPTIONAL MATCH (t:Traveller {type: $traveller_type})-[:STAYED_AT]->(h)
        RETURN h.name AS hotel_name,
               COUNT(t) AS visits,
               h.cleanliness_base AS cleanliness,
               h.comfort_base AS comfort,
               h.facilities_base AS facilities
        ORDER BY visits DESC, cleanliness DESC
        LIMIT 3
    """,

    # 8. Recommend hotels based on age group
    "recommend_based_on_age_group": """
        MATCH (t:Traveller)
        WHERE t.age = $age_group
        MATCH (t)-[:STAYED_AT]->(h:Hotel)
        RETURN h.name AS hotel_name,
               COUNT(t) AS visits,
               h.cleanliness_base AS cleanliness,
               h.comfort_base AS comfort,
               h.facilities_base AS facilities
        ORDER BY visits DESC, cleanliness DESC
        LIMIT 3
    """,

    # 9. Highest-rated hotels in a city
    "highest_rated_in_city": """
        MATCH (h:Hotel)-[:LOCATED_IN]->(c:City)
        WHERE toLower(c.name) = toLower($city)
        RETURN h.name AS hotel_name,
               h.average_reviews_score AS score
        ORDER BY score DESC
        LIMIT 3
    """,

    # 10. Attribute-based hotel filtering
    "search_hotels_by_attribute": """
        MATCH (h:Hotel)
        WHERE (
            ($attribute = 'cleanliness' AND h.cleanliness_base >= $min_cleanliness) OR
            ($attribute = 'comfort' AND h.comfort_base >= 8) OR
            ($attribute = 'facilities' AND h.facilities_base >= 8) OR
            ($attribute = 'luxury' AND h.star_rating >= 4) OR
            ($attribute = 'budget' AND h.star_rating <= 3)
        )
        RETURN h.name AS hotel_name,
               h.star_rating AS stars,
               h.cleanliness_base AS cleanliness,
               h.comfort_base AS comfort,
               h.facilities_base AS facilities
        ORDER BY stars DESC
        LIMIT 5
    """,

    # 11. Hotel profile
    "hotel_profile": """
        MATCH (h:Hotel)
        WHERE toLower(h.name) CONTAINS toLower($hotel)
        MATCH (h)-[:LOCATED_IN]->(c:City)-[:LOCATED_IN]->(country:Country)
        RETURN h.name AS hotel_name,
            h.star_rating AS stars,
            c.name AS city,
            country.name AS country,
            h.cleanliness_base AS cleanliness,
            h.comfort_base AS comfort,
            h.facilities_base AS facilities,
            h.average_reviews_score AS avg_score
        LIMIT 1
    """,

    # 12. Countries without visa requirements
    "countries_without_visa": """
       MATCH (home:Country)
        WHERE toLower(home.name) = toLower($home_country)

        MATCH (dest:Country)
        WHERE dest <> home   // exclude Egypt itself

        OPTIONAL MATCH (home)-[v:NEEDS_VISA]->(dest)
        WITH dest, v
        WHERE v IS NOT NULL AND v.requires_visa = "No"

        RETURN dest.name AS destination
        ORDER BY destination ASC
        LIMIT 20
    """,

}
