from src.helper import load_pdf, text_split, download_hugging_face_embeddings
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv
import os
import time

load_dotenv()

PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY')

print("Loading PDF data...")
extracted_data = load_pdf("data/")
print(f"Loaded {len(extracted_data)} documents")

print("Splitting text...")
text_chunks = text_split(extracted_data)
print(f"Created {len(text_chunks)} text chunks")

print("Loading embeddings model...")
embeddings = download_hugging_face_embeddings()

# Initialize Pinecone v3
pc = Pinecone(api_key=PINECONE_API_KEY)

index_name = "medical-chatbot"

# Create index if it doesn't exist
existing = [i.name for i in pc.list_indexes()]
if index_name not in existing:
    print(f"Creating index '{index_name}'...")
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
    # Wait for index to be ready
    while not pc.describe_index(index_name).status['ready']:
        print("Waiting for index to be ready...")
        time.sleep(2)
    print("Index created!")
else:
    print(f"Index '{index_name}' already exists")

# Get the index
index = pc.Index(index_name)

# Upsert embeddings in batches
print("Creating embeddings and uploading to Pinecone...")
batch_size = 100
texts = [t.page_content for t in text_chunks]

for i in range(0, len(texts), batch_size):
    batch = texts[i:i + batch_size]
    embeds = embeddings.embed_documents(batch)
    vectors = []
    for j, (text, embed) in enumerate(zip(batch, embeds)):
        vectors.append({
            "id": str(i + j),
            "values": embed,
            "metadata": {"text": text}
        })
    index.upsert(vectors=vectors)
    print(f"Uploaded {min(i + batch_size, len(texts))}/{len(texts)} chunks")

print("Done! Vector store created successfully.")
