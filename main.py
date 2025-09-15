import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import chromadb
from mcp.server.fastmcp import FastMCP
from sentence_transformers import SentenceTransformer
import urllib3

# Disable SSL warnings for development
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# === MCP Server ===
server = FastMCP("web-crawler-mcp")

# === Embedding model ===
model = SentenceTransformer("all-MiniLM-L6-v2")

# === Chroma DB ===
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="web-docs")

# === Helper: scrape page ===
def scrape_page(url):
    try:
        # Add headers and handle SSL issues
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        res = requests.get(url, timeout=10, headers=headers, verify=False)
        res.raise_for_status()
    except Exception as e:
        print(f"Failed to fetch {url}: {e}")
        return []

    soup = BeautifulSoup(res.text, "html.parser")

    # Remove irrelevant tags
    for tag in soup(["script", "style", "header", "footer", "nav"]):
        tag.extract()

    text = soup.get_text(separator="\n")
    chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
    return chunks

# === Helper: crawl site ===
def crawl_site(base_url, limit=30):
    visited = set()
    to_visit = [base_url]
    docs, ids = [], []

    while to_visit and len(visited) < limit:
        url = to_visit.pop(0)
        if url in visited:
            continue
        visited.add(url)

        # Scrape page
        chunks = scrape_page(url)
        for i, chunk in enumerate(chunks):
            docs.append(chunk)
            ids.append(f"{url}_{i}")

        # Find new links
        try:
            res = requests.get(url, timeout=10)
            soup = BeautifulSoup(res.text, "html.parser")
            for link in soup.find_all("a", href=True):
                full_url = urljoin(url, link["href"])
                if full_url.startswith(base_url) and full_url not in visited:
                    # Same domain + not visited
                    to_visit.append(full_url)
        except:
            continue

    return docs, ids

# === Initialize with some sample data if crawling fails ===
BASE_URL = "https://www.w3schools.com/java/"
docs, ids = [], []

try:
    print(f"🌐 Attempting to crawl {BASE_URL}...")
    docs, ids = crawl_site(BASE_URL, limit=10)  # Reduced limit for testing
    print(f"📄 Crawled {len(docs)} documents successfully")
except Exception as e:
    print(f"⚠️ Web crawling failed: {e}")
    docs, ids = [], []

# If no documents were crawled, use sample data
if not docs:
    print("💡 Starting with sample data instead...")
    docs = [
        "Java is a high-level, class-based, object-oriented programming language.",
        "Java applications are compiled to bytecode that can run on any JVM.",
        "The main method is the entry point of any Java application.",
        "Variables in Java must be declared with a specific data type."
    ]
    ids = ["sample_1", "sample_2", "sample_3", "sample_4"]

if docs:
    try:
        embeddings = model.encode(docs).tolist()
        
        # Add documents in batches to avoid ChromaDB batch size limit
        BATCH_SIZE = 5000  # Safe batch size (under the 5,461 limit)
        total_docs = len(docs)
        
        for i in range(0, total_docs, BATCH_SIZE):
            end_idx = min(i + BATCH_SIZE, total_docs)
            batch_docs = docs[i:end_idx]
            batch_embeddings = embeddings[i:end_idx]
            batch_ids = ids[i:end_idx]
            
            collection.add(
                documents=batch_docs, 
                embeddings=batch_embeddings, 
                ids=batch_ids
            )
            print(f"📦 Processed batch {i//BATCH_SIZE + 1}: {len(batch_docs)} documents")
        
        print(f"✅ Successfully indexed {len(docs)} documents")
    except Exception as e:
        print(f"❌ Failed to index documents: {e}")
        # Continue anyway so the MCP server can still start
else:
    print("⚠️ No documents available to index.")

# === MCP Resource: list indexed pages ===
@server.resource("web-docs://index")
def list_docs():
    return {"base_url": BASE_URL, "pages_indexed": len(ids)}

# === MCP Tool: semantic search ===
@server.tool()
def search_docs(query: str, top_k: int = 5):
    q_emb = model.encode([query]).tolist()[0]
    results = collection.query(query_embeddings=[q_emb], n_results=top_k)

    matches = []
    for doc, doc_id in zip(results["documents"][0], results["ids"][0]):
        matches.append({"id": doc_id, "snippet": doc})
    return {"matches": matches}

if __name__ == "__main__":
    server.run()
