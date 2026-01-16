# Force App to use pysqlite3
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

# UPDATED IMPORTS HERE
from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb

# setting the environment
DATA_PATH = r"data"
CHROMA_PATH = r"chroma_db"

# initializing chromadb
# Documentation: https://docs.trychroma.com/docs/overview/getting-started
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(name="Sri_Lanka_Guide")

# --- UPDATED LOADER SECTION ---
print("Loading documents...")
# We use the generic DirectoryLoader, but force it to use PyMuPDFLoader for parsing
loader = DirectoryLoader(
    DATA_PATH, 
    glob="*.pdf", 
    loader_cls=PyMuPDFLoader
)
raw_documents = loader.load()
print(f"Loaded {len(raw_documents)} pages.")
# ------------------------------

# splitting the document
# Documentation: https://docs.langchain.com/oss/python/langchain/overview
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300, # smaller chunks for better context matching
    chunk_overlap=100, # overlap between chunks
    length_function=len,
    is_separator_regex=False,
)

chunks = text_splitter.split_documents(raw_documents)

# preparing to be added in chromadb
documents = []
metadata = []
ids = []

i = 0

for chunk in chunks:
    documents.append(chunk.page_content)
    ids.append("ID"+str(i))
    metadata.append(chunk.metadata)
    i += 1

# adding to chromadb
print("Upserting to ChromaDB...")
collection.upsert(
    documents=documents,
    metadatas=metadata,
    ids=ids
)
print("Vector Database Created Successfully!")