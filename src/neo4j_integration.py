from neo4j import GraphDatabase

class Neo4jHandler:
    """
    A class to handle Neo4j database connections and queries.
    """

    def __init__(self, uri, username, password):
        """
        Initialize the Neo4jHandler with connection details.

        :param uri: Neo4j database URI
        :param username: Neo4j username
        :param password: Neo4j password
        """
        self.driver = GraphDatabase.driver(uri, auth=(username, password))

    def close(self):
        """
        Close the connection to the Neo4j database.
        """
        self.driver.close()

    def query(self, query, parameters=None):
        """
        Execute a query on the Neo4j database.

        :param query: Cypher query string
        :param parameters: Optional query parameters
        :return: List of records returned by the query
        """
        with self.driver.session() as session:
            result = session.run(query, parameters)
            return [record for record in result]

# Example usage
if __name__ == "__main__":
    import os
    from dotenv import load_dotenv

    # Load environment variables from .env file
    load_dotenv()

    # Get Neo4j credentials from environment variables
    uri = os.getenv("NEO4J_URI")
    username = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")

    # Initialize Neo4jHandler
    neo4j_handler = Neo4jHandler(uri, username, password)

    # Example query
    query_result = neo4j_handler.query("MATCH (n) RETURN n LIMIT 10")
    for record in query_result:
        print(record)

    # Close the connection
    neo4j_handler.close()