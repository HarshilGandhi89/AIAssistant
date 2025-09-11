import os, json
from dotenv import load_dotenv
import base64
from openai import AzureOpenAI

load_dotenv()

endpoint = os.getenv("AZURE_ENDPOINT_URL")
deployment = os.getenv("AZURE_DEPLOYMENT_NAME")
subscription_key = os.getenv("AZURE_OPENAI_API_KEY")
api_version =  os.getenv("AZURE_API_VERSION")
max_tokens = os.getenv("AZURE_MAX_TOKENS")
temperature = os.getenv("AZURE_TEMPERATURE")
top_p = os.getenv("AZURE_TOP_P")
frequency_penalty = os.getenv("AZURE_FREQUENCY_PENALTY")
presence_penalty = os.getenv("AZURE_PRESENCE_PENALTY")
stop = os.getenv("AZURE_STOP")
stream = os.getenv("AZURE_STREAM")

print("AZURE_ENDPOINT_URL:", os.getenv("AZURE_ENDPOINT_URL"))
print("AZURE_API_VERSION:", os.getenv("AZURE_API_VERSION"))
print("AZURE_API_KEY:", os.getenv("AZURE_OPENAI_API_KEY"))


# Initialize Azure OpenAI client with key-based authentication
client = AzureOpenAI(
    azure_endpoint=endpoint,
    api_key=subscription_key,
    api_version=api_version,
)


#Get the chat prompt from config file
with open("config.json") as f:
    config = json.load(f)

# Include speech result if speech is enabled
messages = config["azure_chat_prompt"]

# Generate the completion
completion = client.chat.completions.create(
    model=deployment,
    messages=messages,
    max_tokens=max_tokens,
    temperature=temperature,
    top_p=top_p,
    frequency_penalty=frequency_penalty,
    presence_penalty=presence_penalty,
    stop=stop,
    stream=stream
)

print(completion.model_dump()['choices'][0]['message']['content'])
    