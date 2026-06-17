import os
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_cohere import CohereRerank

# 1. SET YOUR COHERE API KEY HERE
os.environ["COHERE_API_KEY"] = "3nR9OR6VCzPQxSCoo3nio2S2reoLgmAnvyPsMm17"

# 2. Mocking Enterprise E-Commerce Traffic & Infrastructure Policies
traffic_policies = [
    "Standard checkout API requests are throttled at a maximum threshold of 100 requests per minute per IP address.",
    "During flash sale events, the inventory reservation service enforces a strict lock timeout of 5 seconds per checkout session.",
    "Database read-replicas scale out automatically when CPU utilization exceeds 75 percent for three consecutive minutes.",
    "Payment gateway integration webhooks must process callbacks asynchronously and retry failed attempts with exponential backoff.",
    "All analytical reporting queries executed against the primary database cluster are capped at a maximum execution time of 30 seconds."
]

# Map raw text lines into standard LangChain Document structures
documents = [Document(page_content=policy) for policy in traffic_policies]

print("1. Computing Open-Source Embeddings locally via Hugging Face...")
# Utilizing the free local encoder model
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

print("2. Ingesting candidate policies into the local FAISS Index (Stage 1 Net)...")
vector_store = FAISS.from_documents(documents, embeddings)
base_retriever = vector_store.as_retriever(search_kwargs={"k": 5})

print("3. Mounting the Cohere Cross-Encoder Re-ranker (Stage 2 Filter)...")
# top_n=2 isolates the two highest-scoring contexts to clean up prompt noise
compressor = CohereRerank(model="rerank-english-v3.0", top_n=2)

# Unify vector distance retrieval with deep cross-encoder re-ranking
advanced_retriever = ContextualCompressionRetriever(
    base_compressor=compressor, 
    base_retriever=base_retriever
)

# 4. Execute the Infrastructure Pipeline Target
query = "What is the rate limit for checkout api endpoints?"
print(f"\n🚀 Dispatching Infrastructure Query: '{query}'\n")

compressed_docs = advanced_retriever.invoke(query)

print(f"--- RE-RANKED TRAFFIC CONTEXTS ---\n")
for i, doc in enumerate(compressed_docs):
    print(f"[Rank {i+1}] Relevance Score: {doc.metadata['relevance_score']:.4f}")
    print(f"Content: {doc.page_content}\n")