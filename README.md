# Project Overview
Welcome to our project! This project is built using FastAPI framework to create a fast and modern API with Python.

## Feature
API Endpoint : This project provides various API endpoint to perform specific tasks.
Data Validation : Utilize FastAPI data validation and serialization feature.
Interactive Documentation : Access Swagger UI and ReDoc for interactive API documentation.

## Getting Started 

Follow these steps to set up and run the project locally:

1. Clone the Repository:

> git clone https://github.com/HarshilGandhi89/AIAssistant.git


2. Install Dependency :

> pip install -r requirements.txt

## Run backend project using unicorn
Run the server:
> uvicorn score:app --reload

## Run project using docker
## prerequisite 
Before proceeding, ensure the following software is installed on your machine

Docker: https://www.docker.com/

1. Build the docker image
   > docker build -t your_image_name .
   
   Replace `your_image_name` with the meaningful name for your Docker image

2. Run the Docker Container
   > docker run -it -p 8000:8000 your_image_name
   
   Replace `8000` with the desired port.

## Access the API Documentation
Open your browser and navigate to
http://127.0.0.1:8000/docs for Swagger UI or
http://127.0.0.1:8000/redocs for ReDoc.

For dev setup please set $env:ENV = "dev"
Dev swagger url : http://127.0.0.1:8000/dev/copilot/docs

## Project Structure
`score.py`: Score entry point for FastAPI application

## Configuration

Update the environment variable in `.env` file.

`OPENAI_API_KEY`: Open AI key to use LLM

`DIFFBOT_API_KEY` : Diffbot API key to use DiffbotGraphTransformer

`NEO4J_URI` : Neo4j URL

`NEO4J_USERNAME` : Neo4J database username

`NEO4J_PASSWORD` : Neo4j database user password

`AWS_ACCESS_KEY_ID` : AWS Access key ID

`AWS_SECRET_ACCESS_KEY` : AWS secret access key

# B2B SaaS Platform with Integrated AI Assistant  

[![Watch the video](https://img.youtube.com/vi/SD7m1vtqf4Y/0.jpg)](https://www.youtube.com/watch?v=SD7m1vtqf4Y)

A next-generation B2B SaaS platform designed to streamline workflows, enhance decision-making, and unlock the power of **AI-driven insights**.  

---

##  AI Assistant Integration  

Our platform includes an **embedded AI Assistant** to help your teams:  
- Automate repetitive tasks.  
- Provide context-aware recommendations.  
- Support multi-turn natural language interactions.  
- Empower customer-facing and internal teams with real-time knowledge.  

This assistant sits directly within the product, enabling **instant insights** without switching tools.  

---

##  Retrieval-Augmented Generation (RAG) Pipeline  

We’ve implemented a **RAG (Retrieval-Augmented Generation)** pipeline to provide contextually rich and accurate responses.  

**How it works:**  
1. **Data Ingestion:** Business-critical documents, CRM data, and knowledge bases are indexed.  
2. **Vector Search:** A semantic vector store enables lightning-fast retrieval of relevant context.  
3. **Contextual Generation:** A large language model (LLM) generates answers grounded in retrieved data.  
4. **Continuous Learning:** New data sources are automatically added to maintain freshness.  

Benefits of our RAG approach:  
- Reduces hallucinations from the LLM.  
- Ensures domain-specific accuracy.  
- Scales seamlessly with enterprise datasets.  

---

## 🔗 Product AI Integration  

We built AI **into the core of the product** — not as an add-on.  
- **Smart Recommendations:** AI suggests next best actions, product features, or sales insights.  
- **Embedded Analytics:** Natural language queries over dashboards and KPIs.  
- **Custom Models:** Fine-tuned on customer-specific datasets for maximum relevance.  
- **Security & Compliance:** Data is processed securely with enterprise-grade access control.  

---

## Contact
For questions or support, feel free to contact me at harshil.gandhi@outlook.com
