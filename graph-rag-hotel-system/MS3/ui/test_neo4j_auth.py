from neo4j import GraphDatabase

URI = "neo4j://127.0.0.1:7687"   # use exactly what Desktop shows
USER = "neo4j"
PASSWORD = "mypassword$"         # your password

driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))
with driver.session() as session:
    print(session.run("RETURN 1 AS ok").single()["ok"])
driver.close()
