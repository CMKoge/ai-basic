# Force App to use pysqlite3
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

import chromadb
import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

# 1. Configure Google Gemini
# Ensure you have API_KEY in your .env file
genai.configure(api_key=os.environ["API_KEY"])

# setting the environment
DATA_PATH = r"data"
CHROMA_PATH = r"chroma_db"

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(name="Sri_Lanka_Guide")

user_query = input("What do you want to know about Sri Lanka?\n\n")

# 2. Query ChromaDB as before
results = collection.query(
    query_texts=[user_query],
    n_results=1
)

# 3. Construct the System Prompt (Context)
# We prepare the instruction separately to pass it to the model config
# Guardrails to ensure the model only uses provided context
context_data = str(results['documents'])
system_instruction = f"""
You are a helpful assistant. You answer questions about growing Sri Lanka. 
But you only answer based on knowledge I'm providing you. You don't use your internal 
knowledge and you don't make things up.
If you don't know the answer, just say: I don't know
--------------------
The data:
{context_data}
"""

# 4. Initialize the Model (Gemini 2.5 Flash-Lite)
# We pass the system_instruction here so it persists for the session
model = genai.GenerativeModel(
    model_name="gemini-2.5-flash-lite",
    system_instruction=system_instruction
)

print("\n\n---------------------\n\n")

# 5. Generate Response
# simpler syntax than OpenAI: just model.generate_content(message)
try:
    response = model.generate_content(user_query)
    print(response.text)
except Exception as e:
    print(f"An error occurred: {e}")