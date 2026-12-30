import os
import json
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import (
    OllamaEmbeddingFunction,
)

# --- Configuration ---
OUTPUT_JSON_DIR = "output"
RESULT_FILE = "ranked_output.json"
MODEL_REPO = "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF"
MODEL_FILE = "tinyllama-1.1b-chat-v1.0.Q5_K_S.gguf"
MODEL_CACHE = "./models"
MODEL_PATH = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE, cache_dir=MODEL_CACHE)

def get_vector_collection() -> chromadb.Collection:
    """Gets or creates a ChromaDB collection for vector storage.

    Creates an Ollama embedding function using the nomic-embed-text model and initializes
    a persistent ChromaDB client. Returns a collection that can be used to store and
    query document embeddings.

    Returns:
        chromadb.Collection: A ChromaDB collection configured with the Ollama embedding
            function and cosine similarity space.
    """
    ollama_ef = OllamaEmbeddingFunction(
        url="http://localhost:11434/api/embeddings",
        model_name="nomic-embed-text:latest",
    )

    chroma_client = chromadb.PersistentClient(path="./demo-rag-chroma")
    return chroma_client.get_or_create_collection(
        name="rag_app",
        embedding_function=ollama_ef,
        metadata={"hnsw:space": "cosine"},
    )

# --- Load and Parse JSON Chunks ---
def load_chunks_from_json_dir(json_dir):
    chunks = []
    for filename in os.listdir(json_dir):
        if filename.endswith(".json"):
            path = os.path.join(json_dir, filename)
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for idx, section in enumerate(data):
                    text = section.get("content", "").strip()
                    section_title = section.get("section-header", "")
                    page = section.get("page", -1)
                    if text:
                        chunks.append({
                            "id": f"{filename}_{idx}",
                            "document": text,
                            "metadata": {
                                "section": section_title,
                                "page": page,
                                "source": filename
                            }
                        })
    return chunks

# --- Add Chunks to Vector DB ---
def index_chunks(collection, chunks):
    print(f"📥 Indexing {len(chunks)} chunks into ChromaDB...")
    documents = [c["document"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    ids = [c["id"] for c in chunks]

    collection.add(documents=documents, metadatas=metadatas, ids=ids)
    print("✅ All chunks indexed.")

# --- Query Vector DB ---
def query_top_chunks(collection, persona, jtbd, top_k=10):
    query_text = f"{persona}. Job: {jtbd}"
    result = collection.query(query_texts=[query_text], n_results=top_k)

    retrieved = []
    for doc, meta in zip(result["documents"][0], result["metadatas"][0]):
        retrieved.append({
            "section": meta.get("section"),
            "text": doc
        })
    return retrieved

# --- Prompt builder ---
def build_prompt(persona, jtbd, sections):
    return f"""
You are an intelligent assistant. Your task is to help a user with the following persona and job:

Persona: {persona}
Job To Be Done: {jtbd}

You are given structured section data (section headers and texts) from multiple documents.

Your job is to:
1. Carefully read the input sections.
2. Select the top 5 most relevant section headers for the user's goals.
3. From all subsection texts, pick 5 *verbatim* excerpts that are most relevant.

Important:
- Do NOT summarize or reword anything.
- The "text" field in your output *must exactly match* one of the original subsection texts.
- Only select texts from the provided input.
- Output MUST be valid JSON and follow the schema below.

--- Input Sections (JSON) ---

{json.dumps(sections, indent=2, ensure_ascii=False)}

--- Your Output Format ---

{{
  "top_sections": [
    "Title of section 1",
    "Title of section 2",
    ...
  ],
  "top_subsections": [
    {{
      "section": "The section heading where this came from",
      "text": "Exact matching text from the input"
    }},
    ...
  ]
}}
"""

# --- Main ---
if __name__ == "__main__":
    # Persona setup
    persona = "Travel Planner"
    jtbd = "Plan a trip of 4 days for a group of 10 college friends."

    print("Loading structured chunks...")
    chunks = load_chunks_from_json_dir(OUTPUT_JSON_DIR)
    print(f"Loaded {len(chunks)} chunks")

    collection = get_vector_collection()

    if not collection.count():
        index_chunks(collection, chunks) 
    else:
        print("ℹ️ Collection already has data. Skipping indexing.")

    print("🔍 Performing semantic search...")
    top_chunks = query_top_chunks(collection, persona, jtbd, top_k=20)

    with open("top_chunks.json", "w", encoding="utf-8") as f:
        f.write(str(top_chunks))

    print("Building prompt...")
    prompt = build_prompt(persona, jtbd, chunks)

    print("Loading TinyLlama model...")
    llm = Llama(model_path=MODEL_PATH, n_ctx=2048, n_threads=8)

    print("Running inference...")
    response = llm(prompt, max_tokens=1024, stop=["</s>"], echo=False)
    result_text = response["choices"][0]["text"].strip()

    print("\n--- MODEL OUTPUT ---\n")
    print(result_text)

    with open("output_phase3.json", "w", encoding="utf-8") as f:
        f.write(result_text)

    print(f"\n✅ Output saved to output_phase3.json")