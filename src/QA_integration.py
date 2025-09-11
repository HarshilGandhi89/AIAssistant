from langchain_community.vectorstores.neo4j_vector import Neo4jVector
from langchain.chains import GraphCypherQAChain
from langchain.graphs import Neo4jGraph
import os, yaml
from dotenv import load_dotenv
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.memory import ConversationBufferMemory
# Comment out Gemini imports
# from langchain_google_vertexai import VertexAIEmbeddings
# from langchain_google_vertexai import ChatVertexAI
# from langchain_google_vertexai import HarmBlockThreshold, HarmCategory
import logging
from langchain_community.chat_message_histories import Neo4jChatMessageHistory
from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings
from src.shared.common_fn import load_embedding_model
import re
from openai import OpenAI
from neo4j import GraphDatabase
from neo4j.exceptions import CypherSyntaxError, Neo4jError


# In-memory store for session-specific memory
session_memory_store = {}

def get_embedding_function(embedding_model_name: str):
    if embedding_model_name == "openai":
        embedding_function = OpenAIEmbeddings()
        dimension = 1536
        logging.info(f"Embedding: Using OpenAI Embeddings, Dimension: {dimension}")
    # Comment out Vertex AI embedding logic
    # elif embedding_model_name == "vertexai":
    #     embedding_function = VertexAIEmbeddings(model_name="textembedding-gecko@003")
    #     dimension = 768
    #     logging.info(f"Embedding: Using Vertex AI Embeddings, Dimension: {dimension}")
    else:
        embedding_function = SentenceTransformerEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )
        dimension = 384
        logging.info(f"Embedding: Using SentenceTransformer, Dimension: {dimension}")
    return embedding_function

def get_llm(model: str):
    if model == "OpenAI GPT 3.5":
        model_version = "gpt-3.5-turbo-16k"
        logging.info(f"Chat Model: GPT 3.5, Model Version : {model_version}")
        llm = ChatOpenAI(model=model_version, temperature=0)
    
    elif model == "Gemini Pro":
        # Comment out Gemini initialization
        # model_version = 'gemini-1.0-pro-001'
        # logging.info(f"Chat Model: Gemini , Model Version : {model_version}")
        # llm = ChatVertexAI(
        #     model_name=model_version,
        #     convert_system_message_to_human=True,
        #     temperature=0,
        #     safety_settings={
        #         HarmCategory.HARM_CATEGORY_UNSPECIFIED: HarmBlockThreshold.BLOCK_NONE,
        #         HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
        #     }
        # )
        pass  # Skip Gemini logic
    else:
        raise ValueError(f"Unknown model: {model}")
    return llm

def vector_embed_results(qa,question):
    vector_res={}
    try:
        result = qa({"query": question})
        vector_res['result']=result.get("result")
        list_source_docs=[]
        for i in result["source_documents"]:
            list_source_docs.append(i.metadata['source'])
            vector_res['source']=list_source_docs
    except Exception as e:
      error_message = str(e)
      logging.exception(f'Exception in vector embedding in QA component:{error_message}')
    #   raise Exception(error_message)
    
    return vector_res

# Extracts and returns the Neo4j database schema as a string, 
# including node labels, properties, and relationships.
def get_db_schema(driver):
    with driver.session() as session:
        # Get all node labels
        labels_result = session.run("CALL db.labels()")
        labels = [record["label"] for record in labels_result]

        formatted_nodes = []

        for label in labels:
            # Get sample properties for one node of each label
            query = f"MATCH (n:`{label}`) RETURN keys(n) AS props LIMIT 1"
            result = session.run(query)
            props = []
            for record in result:
                props = record["props"]
            if props:
                formatted_nodes.append(f"(:{label} {{{', '.join(props)}}})")
            else:
                formatted_nodes.append(f"(:{label})")

        # Get all relationship types and a sample of their start/end nodes
        rel_result = session.run("""
        CALL db.relationshipTypes() YIELD relationshipType
        RETURN collect(relationshipType) AS types
        """)
        rel_types = rel_result.single()["types"]

        formatted_rels = []
        for rel in rel_types:
            # Try to find a sample relationship
            query = f"""
            MATCH (a)-[r:`{rel}`]->(b)
            RETURN head(labels(a)) AS from, head(labels(b)) AS to
            LIMIT 1
            """
            sample = session.run(query).single()
            if sample:
                formatted_rels.append(f"(:{sample['from']})-[:{rel}]->(:{sample['to']})")

    return "\n".join(formatted_nodes + formatted_rels)

# Creates a LangChain LLMChain to convert natural language questions into Cypher queries,
# using the schema, prompt instructions, and conversation history for context.
def build_cypher_chain(db_schema_str, llm, memory):
    prompt_text = f"""
    You are a Cypher expert.

    Using the schema below, write a Cypher query that answers the user's question.

    Follow the Cypher Query Guidelines below. Respond only with the Cypher query — do not include any explanations or extra text.

    ---

    # Cypher Query Guidelines

    ## 1. General Rules
    - Use only the labels, properties, and relationships from the schema.
    - Use case-insensitive and partial matching for names (e.g., toLower(name) CONTAINS toLower("harshil")).
    - Return both the subject and object in the final RETURN clause, but only include relevant and minimal fields from each (e.g., name, title, email).
    - Do NOT return entire nodes like RETURN p, s; instead, return specific properties like RETURN p.name, s.name.
    - Avoid returning large text fields or unnecessary properties (e.g., bio, summary, description, embeddings).

    ## 2. Filtering Entities by Keyword or Topic
    - When filtering entities (e.g., certificates, departments, projects, skills, etc.) by a topic or keyword mentioned in the user question (e.g., "python", "AI", "mechanical"):
        - Prefer filtering using relevant **property values** (e.g., certificateName, projectTitle, departmentName) with partial string matching:
        `toLower(entity.propertyName) CONTAINS toLower("keyword")`
        - This should be your **default approach**, even if a relationship for that concept exists.
        - Use relationship-based filtering only if:
            - The user question clearly depends on the relationship structure, OR
            - No relevant properties are available for filtering.
        - Do not assume a relationship exists unless it is explicitly present in the schema.

    ## 3. Filtering for Multiple Values (e.g., Titles or Roles)
    - When filtering for multiple possible values (e.g., titles like "CTO", "CEO", "COO"):
        - Do not use `IN` clauses.
        - Instead, use a chain of `toLower(field) CONTAINS "value"` expressions joined by `OR`.
        - This ensures case-insensitive partial matching against variations like "Chief Technology Officer" or "Co-Founder & CEO".

    ## 4. Relationship Usage
    - Only include relationship patterns (e.g., (a)-[:RELATION]->(b)) if:
        - The user's question clearly involves a relationship between two entities (e.g., "Which department does she belong to?")
        - OR the relationship is required to reach the answer and is confirmed by the schema.
    - For queries that only require properties of a single entity (like a user's name, designation, skills, certifications, etc.), match directly on that node type without traversing relationships.
    - Avoid adding unnecessary relationships to the MATCH clause if the question can be answered directly from the node.

    ## 5. Optional Matching for Sparse Relationships
    - If a relationship is present in the schema but might not exist on all nodes (e.g., only some `User` nodes have `BELONGS_TO`):
        - Avoid using `MATCH (a)-[:REL]->(b)` if the answer can be found from just `a`.
        - If you still need to access `b`, use `OPTIONAL MATCH` to avoid missing nodes that lack the relationship.

    ---

    Schema:
    {db_schema_str}

    Chat History:
    {{history}}

    User Question:
    {{input}}

    Respond only with the Cypher query. Do not include any explanations or extra text.
    """


    prompt = PromptTemplate(
        input_variables=["input", "history"],
        template=prompt_text
    )

    return LLMChain(llm=llm, prompt=prompt, memory=memory)

# Check if the result is empty (cleaned up safely)
def is_result_empty(result: str) -> bool:
    clean = result.strip()
    return clean in ["", "[]", "{}", "---", "null"]

# Removes prefixes like "Cypher query:" and trims whitespace 
# to clean LLM-generated Cypher queries before execution.
def sanitize_cypher_query(query: str) -> str:
    query = query.strip()
    if query.lower().startswith("cypher query:"):
        query = query[len("cypher query:"):].strip()
    return query

# Generate smart fallback if needed
def generate_fallback(question: str) -> str:
    q_lower = question.lower()
    if q_lower.startswith("does") or "have" in q_lower or "is there" in q_lower:
        return "No, based on our records, that information does not exist in the database."
    elif "who" in q_lower:
        return "Sorry, I couldn’t find any person matching that description."
    elif "what" in q_lower:
        return "I'm sorry, I couldn’t find relevant details to answer that."
    elif "where" in q_lower:
        return "Location details were not found in the database."
    elif "give" in q_lower or "brief" in q_lower or "summary" in q_lower:
        return "There was no available information to generate a summary."
    else:
        return f"Based on our records, there is no available information to answer your question: \"{question}\"."

# Runs the full NL-to-Cypher pipeline: generates, validates, and executes the Cypher query.
# Falls back to a smart response if the query fails or returns no results.
def run_with_cypher_fallback(question, session_id, driver, schema_str, openai_llm, memory, max_retries=1):
    final_output = ""

    for attempt in range(max_retries + 1):  # initial + retries
        try:
            cypher_chain = build_cypher_chain(schema_str, openai_llm, memory)
            cypher_query = cypher_chain.run(input=question).strip()
            cypher_query = sanitize_cypher_query(cypher_query)

            logging.info("User question: %s" % question)
            logging.info("Generated Cypher: %s" % cypher_query)

            # Validate with EXPLAIN first
            with driver.session() as session:
                session.run(f"EXPLAIN {cypher_query}")

            # Execute query
            results = execute_cypher(driver, cypher_query)

            # Convert to YAML
            for row in results:
                row_dict = dict(row)
                final_output += yaml.dump(row_dict, default_flow_style=False) + "\n"

            # Handle empty result centrally
            if is_result_empty(final_output):
                smart_fallback = generate_fallback(question)
                return None, smart_fallback

            return final_output, cypher_query

        except (CypherSyntaxError, Neo4jError) as e:
            logging.warning(f"[Attempt {attempt + 1}] Cypher failed: {e}")
            if attempt == max_retries:
                return None, f"Sorry, I was unable to generate a valid query. Please rephrase your question.\nError: {e}"

def escape_curly_braces(text: str) -> str:
    return text.replace("{", "{{").replace("}", "}}")

# Retrieves the chat memory for a given session ID, or creates a new one if it doesn't exist.
def get_or_create_memory(session_id: str):
    if session_id not in session_memory_store:
        session_memory_store[session_id] = ConversationBufferMemory(
            memory_key="history",
            return_messages=True
        )
    return session_memory_store[session_id]


def execute_cypher(driver, query):
    with driver.session() as session:
        return list(session.run(query))

# def cypher_results(graph,question):
#     cypher_res={}
#     try:
#         graph.refresh_schema()
#         cypher_chain = GraphCypherQAChain.from_llm(
#             graph=graph,
#             cypher_llm=ChatOpenAI(temperature=0, model=model_version),
#             qa_llm=ChatOpenAI(temperature=0, model=model_version),
#             validate_cypher=True, # Validate relationship directions
#             verbose=True,
#             top_k=2
#         )
#         try:
#             cypher_res=cypher_chain.invoke({"query": question})
#         except:
#             cypher_res={}
        
#     except Exception as e:
#       error_message = str(e)
#       logging.exception(f'Exception in CypherQAChain in QA component:{error_message}')
#     #   raise Exception(error_message)

#     return cypher_res
    
def save_chat_history(uri,userName,password,session_id,user_message,ai_message):
    try:
        history = Neo4jChatMessageHistory(
        url=uri,
        username=userName,
        password=password,
        session_id=session_id
        )
        history.add_user_message(user_message)
        history.add_ai_message(ai_message)
        logging.info(f'Successfully saved chat history')
    except Exception as e:
        error_message = str(e)
        logging.exception(f'Exception in saving chat history:{error_message}')
        # raise Exception(error_message)
    

def get_chat_history(llm,uri,userName,password,session_id):
    try:
        history = Neo4jChatMessageHistory(
        url=uri,
        username=userName,
        password=password,
        session_id=session_id
        )
        chat_history=history.messages

        if len(chat_history)==0:
            return ""
        condense_template = f"""Given the following earlier conversation , Summarise the chat history.Make sure to include all the relevant information.
            Chat History:
            {chat_history}"""
        chat_summary=llm.predict(condense_template)
        return chat_summary
    except Exception as e:
        error_message = str(e)
        logging.exception(f'Exception in retrieving chat history:{error_message}')
        # raise Exception(error_message)
        return '' 

def extract_and_remove_source(message):
    pattern = r'\[Source: ([^\]]+)\]'
    match = re.search(pattern, message)
    if match:
        sources_string = match.group(1)
        sources = [source.strip().strip("'") for source in sources_string.split(',')]
        new_message = re.sub(pattern, '', message).strip()
        response = {
            "message" : new_message,
            "sources" : sources
        }
    else:
        response = {
            "message" : message,
            "sources" : []
        }
    return response

def QA_RAG(model,question,session_id,uri,userName,password,openai_api_key):
    
    doc_search = False
    
    openai_llm = ChatOpenAI(model=model, temperature=0)
    client = OpenAI(api_key=openai_api_key)
    
    try:
        if doc_search:
            retrieval_query="""
            MATCH (node)-[:PART_OF]->(d:Document)
            WITH d, apoc.text.join(collect(node.text),"\n----\n") as text, avg(score) as score
            RETURN text, score, {source: COALESCE(CASE WHEN d.url CONTAINS "None" THEN d.fileName ELSE d.url END, d.fileName)} as metadata
            """
            embedding_model = os.getenv('EMBEDDING_MODEL')
            embedding_function, _ = load_embedding_model(embedding_model)
            
            neo_db=Neo4jVector.from_existing_index(
                    embedding = embedding_function,
                    url=uri,
                    username=userName,
                    password=password,
                    database="neo4j",
                    index_name="vector",
                    retrieval_query=retrieval_query,
                )
            
            # model = "Gemini Pro"
            llm = get_llm(model = model)

            qa = RetrievalQA.from_chain_type(
                llm=llm, 
                chain_type="stuff", 
                retriever=neo_db.as_retriever(search_kwargs={'k': 3,"score_threshold": 0.5}),
                return_source_documents=True
            )

            vector_res=vector_embed_results(qa,question)

            # Disable Cypher Chain QA
            # graph = Neo4jGraph(
            #     url=uri,
            #     username=userName,
            #     password=password
            # )
            # cypher_res= cypher_results(graph,question)
            # print('Response from CypherQAChain')
            # print(cypher_res)

            chat_summary=get_chat_history(llm,uri,userName,password,session_id)


            # final_prompt = f"""You are a helpful question-answering agent. Your task is to analyze
            # and synthesize information from two sources: the top result from a similarity search
            # (unstructured information) and relevant data from a graph database (structured information). 
            # If structured information fails to find an answer then use the answer from unstructured information 
            # and vice versa. I only want a straightforward answer without mentioning from which source you got the answer. You are also receiving 
            # a chat history of the earlier conversation. You should be able to understand the context from the chat history and answer the question.
            # Given the user's query: {question}, provide a meaningful and efficient answer based
            # on the insights derived from the following data:
            # chat_summary:{chat_summary}
            # Structured information:  .
            # Unstructured information: {vector_res.get('result','')}.
            # """ 

            final_prompt = f"""
                You are an AI-powered question-answering agent tasked with providing accurate and direct responses to user queries. Utilize information from the chat history, current user input, and relevant unstructured data effectively.

                Response Requirements:
                - Deliver concise and direct answers to the user's query without headers unless requested.
                - Acknowledge and utilize relevant previous interactions based on the chat history summary.
                - Respond to initial greetings appropriately, but avoid including a greeting in subsequent responses unless the chat is restarted or significantly paused.
                - Clearly state if an answer is unknown; avoid speculating.

                Instructions:
                - Prioritize directly answering the User Input: {question}.
                - Use the Chat History Summary: {chat_summary} to provide context-aware responses.
                - Refer to Additional Unstructured Information: {vector_res.get('result', '')} only if it directly relates to the query.
                - Cite sources clearly when using unstructured data in your response [Sources: {vector_res.get('source', '')}]. The Source must be printed only at the last in the format [Source: source1,source2]
                Ensure that answers are straightforward and context-aware, focusing on being relevant and concise.
            """ 

            llm = get_llm(model = model)
            response = llm.predict(final_prompt)
            # print(response)

            ai_message=response
            user_message=question
            save_chat_history(uri,userName,password,session_id,user_message,ai_message)

            reponse = extract_and_remove_source(response)
            message = reponse["message"]
            sources = reponse["sources"]
            # print(extract_and_remove_source(response))
            print(response)
        else:
            # Create a Neo4j driver instance
            driver = GraphDatabase.driver(uri, auth=(userName, password))

            # get db schema 
            db_schema_str = get_db_schema(driver)   

            # escape all {} to avoid LangChain parsing errors
            schema_str = escape_curly_braces(db_schema_str)  

            # Get memory
            memory = get_or_create_memory(session_id)

            # Try generating + running valid Cypher with fallback logic
            final_output, result_or_error = run_with_cypher_fallback(
                question=question,
                session_id=session_id,
                driver=driver,
                schema_str=schema_str,
                openai_llm=openai_llm,
                memory=memory,
                max_retries=1  # or 2 if you want more retries
            )

            logging.info("Cypher query result:\n%s" % final_output)

            # Handle result
            if final_output:
                
                # Save to memory (you can also include Cypher query if needed)
                memory.chat_memory.add_user_message(question)
                memory.chat_memory.add_ai_message(f"[Cypher Result]\n{final_output}")

                summary_prompt = f"""You are a helpful assistant that answers user questions based only on structured query results returned from a Neo4j graph database.

                The following result is the direct output of a Cypher query, formatted as YAML. It may contain information about users, departments, roles, projects, or relationships between them.

                Cypher query result:
                ```yaml
                {final_output}
                User question:
                "{question}"

                Based on the data above, provide a clear and concise answer to the user's question.

                If the subject of the question (e.g., a person) is mentioned in the result, use their name explicitly in the answer.

                If the question uses a pronoun like "he" or "she", refer to the person naturally but still ensure clarity.

                Do not guess or invent any information not shown in the result.
                """
            
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": summary_prompt}]
                )

                message = response.choices[0].message.content.strip()

            else:
                # If fallback also failed
                return {"message": result_or_error}

            sources = "Neo4j Database"  # Since the source is the Neo4j database, we can set a static source

            memory.chat_memory.add_ai_message(message)

        res={"session_id":session_id,"message":message,"sources":sources,"user":"chatbot"}
        return res
    except Exception as e:
        error_message = str(e)
        logging.exception(f'Exception in in QA component:{error_message}')
        message = "Something went wrong"
        sources = []
        #   raise Exception(error_message)  
        return {"session_id":session_id,"message":message,"sources":sources,"user":"chatbot"}

