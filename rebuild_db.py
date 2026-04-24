import json
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document

# 1. Load the free, local embedding model (NO API KEY NEEDED!)
print("Downloading open-source embedding model...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 2. Load your scheme data (change 'ultimate_schemes.json' if your file name is different)
print("Loading JSON data...")
with open("ultimate_schemes.json", "r", encoding="utf-8") as f:
    schemes_data = json.load(f)

# 3. Convert JSON to LangChain Documents
documents = []
for scheme in schemes_data:
    # Combine the relevant info into a single searchable text block
    content = f"Scheme Name: {scheme.get('scheme_name', '')}\n"
    content += f"Details: {scheme.get('details', '')}\n"
    content += f"Eligibility: {scheme.get('eligibility_criteria', '')}\n"
    content += f"Benefits: {scheme.get('benefits', '')}\n"
    
    # Store the scheme name as metadata
    doc = Document(page_content=content, metadata={"name": scheme.get('scheme_name', '')})
    documents.append(doc)

# 4. Build the new, Google-free ChromaDB
print("Building new ChromaDB...")
vectorstore = Chroma.from_documents(
    documents=documents, 
    embedding=embeddings, 
    persist_directory="./scheme_db"
)

print("Success! Database rebuilt. ")