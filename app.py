
import os
import torch
import chromadb

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM


# ==========================================
# CONFIGURATION
# ==========================================

DOCUMENT_PATH = "documents/company_policy.txt"
VECTOR_DB_PATH = "./chroma_db"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


# ==========================================
# STEP 1: LOAD EMBEDDING MODEL
# ==========================================

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

print("Embedding model loaded successfully!")


# ==========================================
# STEP 2: LOAD LLM
# ==========================================

print("\nLoading language model...")

tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)

llm = AutoModelForCausalLM.from_pretrained(
    LLM_MODEL,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True
)

llm.eval()

print("LLM loaded successfully!")


# ==========================================
# STEP 3: LOAD DOCUMENT
# ==========================================

def load_document():

    if not os.path.exists(DOCUMENT_PATH):
        raise FileNotFoundError(
            f"Document not found: {DOCUMENT_PATH}"
        )

    with open(DOCUMENT_PATH, "r", encoding="utf-8") as file:
        text = file.read()

    print("\nDocument loaded successfully!")

    return text


# ==========================================
# STEP 4: CHUNK DOCUMENT
# ==========================================

def split_into_chunks(text):

    chunks = [
        chunk.strip()
        for chunk in text.split("\n\n")
        if chunk.strip()
    ]

    print("Total chunks created:", len(chunks))

    return chunks


# ==========================================
# STEP 5: GENERATE EMBEDDINGS
# ==========================================

def generate_embeddings(chunks):

    embeddings = embedding_model.encode(chunks)

    print("Embeddings generated successfully!")

    return embeddings


# ==========================================
# STEP 6: INITIALIZE CHROMADB
# ==========================================

client = chromadb.PersistentClient(
    path=VECTOR_DB_PATH
)

collection = client.get_or_create_collection(
    name="company_policy",
    metadata={"hnsw:space": "cosine"}
)


# ==========================================
# STEP 7: STORE DOCUMENTS
# ==========================================

def store_documents(chunks, embeddings):

    ids = [
        f"chunk_{i}"
        for i in range(len(chunks))
    ]

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings.tolist()
    )

    print("Documents stored in ChromaDB!")


# ==========================================
# STEP 8: RETRIEVE RELEVANT DOCUMENTS
# ==========================================

def retrieve_documents(question, top_k=2):

    question_embedding = embedding_model.encode(question)

    results = collection.query(
        query_embeddings=[
            question_embedding.tolist()
        ],
        n_results=min(top_k, collection.count())
    )

    documents = results["documents"][0]

    print("\nRetrieved documents:")

    for document in documents:
        print("-", document)

    return documents


# ==========================================
# STEP 9: GENERATE ANSWER USING LLM
# ==========================================

def generate_answer(question, retrieved_documents):

    context = "\n".join(retrieved_documents)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a company policy assistant. "
                "Answer using only the supplied context. "
                "If the answer is not available in the "
                "context, say you do not have enough information. "
                "Do not invent company policies."
            )
        },
        {
            "role": "user",
            "content": f"""
Context:
{context}

Question:
{question}

Provide a clear and concise answer.
"""
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    with torch.no_grad():

        outputs = llm.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_tokens = outputs[
        0
    ][
        inputs["input_ids"].shape[1]:
    ]

    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return answer.strip()


# ==========================================
# STEP 10: MAIN RAG PIPELINE
# ==========================================

def main():

    print("\n================================")
    print("       RAG APPLICATION")
    print("================================")

    # Load document
    text = load_document()

    # Create chunks
    chunks = split_into_chunks(text)

    if not chunks:
        raise ValueError("No document chunks found.")

    # Generate embeddings
    embeddings = generate_embeddings(chunks)

    # Store documents
    store_documents(chunks, embeddings)

    # Interactive question-answering loop
    while True:

        question = input(
            "\nAsk a question (type 'exit' to quit): "
        ).strip()

        if question.lower() == "exit":
            print("Exiting RAG application.")
            break

        if not question:
            print("Please enter a question.")
            continue

        # Retrieve relevant context
        retrieved_documents = retrieve_documents(question)

        if not retrieved_documents:
            print("No relevant documents found.")
            continue

        # Generate answer
        answer = generate_answer(
            question,
            retrieved_documents
        )

        print("\n================================")
        print("          AI ANSWER")
        print("================================")

        print(answer)

def main_2():
    print("STEP 1: Starting application", flush=True)

    print("STEP 2: Loading document", flush=True)
    document = load_document()

    print("STEP 3: Creating chunks", flush=True)
    chunks = split_into_chunks(document)

    print("STEP 4: Generating embeddings", flush=True)
    embeddings = embedding_model.encode(chunks)

    print("STEP 5: Storing documents", flush=True)
    store_documents(chunks, embeddings)

    print("STEP 6: Application ready", flush=True)

    while True:
        question = input("\nAsk a question (or type 'exit'): ")

        if question.lower() == "exit":
            break

        context = retrieve_documents(question)
        answer = generate_answer(question, context)

        print("\nAnswer:", answer)
# ==========================================
# APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
