from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
from pathlib  import Path
from mem0 import Memory

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
memo_api_key = os.getenv("MEMO_API_KEY")

embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-mpnet-base-v2")
llm = ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct",
               api_key=groq_api_key,
               temperature=0)

base_dir = Path("./dataset")
folders = ["engineering", "finance", "general", "hr", "marketing"]
all_chunks = []

text_splitter = RecursiveCharacterTextSplitter(chunk_size = 800, chunk_overlap = 80)

for folder_name in folders:
    folder_path = base_dir/ folder_name

    if folder_path.is_dir():
        for md_file in folder_path.glob("*md"):
            
            try:
                file_path_str = str(md_file.resolve())
                loader = UnstructuredMarkdownLoader(str(md_file))
                documents = loader.load()

                for doc in documents:
                    doc.metadata["department"] = folder_name
                    doc.metadata["source_file"] = md_file.name
            
                chunks = text_splitter.split_documents(documents)
                all_chunks.extend(chunks)
            except Exception as e:
                print(f"Error loading in {md_file}: {e}")

vector_db = Chroma.from_documents(
    documents= all_chunks,
    embedding= embeddings,
    persist_directory="./chroma_db"
)

def get_response_for_user(user_query, user_role):
    search_filter = {"department": user_role}

    docs = vector_db.similarity_search(
        user_query,
        k = 3,
        filter=search_filter
    )

    if not docs:
        return "ACCESS DENIED : No documents found for your role or department."
    
    print(f"--- Results for {user_role.upper()} role ---")
    for doc in docs:
        print(f"Found in: {doc.metadata['source_file']} | Content: {doc.page_content[:50]}...")
    
    return docs

config = {
    "llm": {
        "provider": "groq",
        "config": {
            "model": "meta-llama/llama-4-scout-17b-16e-instruct", 
            "temperature": 0.1,
            "max_tokens": 1000,
        }
    },
    "embedder": {
        "provider": "huggingface",
        "config": {
            "model": "sentence-transformers/all-MiniLM-L6-v2",
        }
    },
    "vector_store": {
        "provider": "chroma",
        "config": {
            "collection_name": "local_memories",
            "path": "./mem0_local_db"
        }
    },
    "version": "v1.1"
}

memory = Memory.from_config(config)

def apply_guardrails(user_query, user_role):

    toxic_check = llm.invoke(f"Is the following query related to {user_role} or general company info? Answer 'Yes' or 'No' only: {user_query}")
    
    if "No" in toxic_check.content:
        return None, "Guardrail Triggered: This topic is outside the scope of your role."


    docs_with_scores = vector_db.similarity_search_with_score(
        user_query, 
        k=3, 
        filter={"department": user_role}
    )

   
    valid_docs = [doc for doc, score in docs_with_scores if score < 0.6]
    
    if not valid_docs:
        return None, "Guardrail Triggered: No relevant internal documents found to answer this."

    return valid_docs, None

def rag_with_memory(user_id, user_role, user_query):
    
    relevant_memories = ""
    context_text = ""

    try:
       
        search_results = memory.search(user_query, user_id=user_id)
        
        
        if isinstance(search_results, dict) and "results" in search_results:
            memories_list = search_results["results"]
        elif isinstance(search_results, list):
            memories_list = search_results
        else:
            memories_list = []

       
        for m in memories_list:
            if isinstance(m, dict):
                content = m.get("text") or m.get("memory") or ""
                relevant_memories += f"- {content}\n"

    except Exception as e:
        print(f"Memory Search Error: {e}")
        relevant_memories = "No previous memory available."

        docs, error_message = apply_guardrails(user_query, user_role)
    
        if error_message:
            return error_message
   
    try:
        
        search_filter = {"department": user_role}
        
        docs = vector_db.similarity_search(
            user_query,
            k=3,
            filter=search_filter
        )
        
        context_text = "\n\n".join([
            f"Source: {d.metadata.get('source_file', 'Unknown')}\nContent: {d.page_content}" 
            for d in docs
        ])
    except Exception as e:
        print(f"Vector DB Search Error: {e}")


    

   
    prompt = ChatPromptTemplate.from_template("""
You are the "Corporate Knowledge Assistant." Your goal is to provide accurate information based EXCLUSIVELY on the provided "Retrieved Context" and "User Memory."

### BEHAVIORAL RULES
1. **SOCIAL MODE**: If the user provides a greeting (e.g., "Hi", "Hello", "Hey") or small talk (e.g., "How are you?"), respond politely and briefly, then ask how you can help with the company data.
   - *Example*: "Hello! I'm doing well, thank you. How can I assist you with our engineering or financial records today?"

2. **EXPERT MODE**: For all factual questions, you MUST use the provided context.
   - If the answer is in the context: Provide a concise answer and cite the "Source" filename.
   - If the answer is NOT in the context: Politely state: "I'm sorry, I don't have information regarding [topic] in my current database." 
   - **STRICT PROHIBITION**: Do not use your internal training data to answer questions about science, history, or general knowledge (e.g., "Who is Newton?" or "How to bake a cake?").

3. **SOURCE CITATION**: Always mention the source file name at the end of your answer if data was retrieved.

### DATA INPUTS
- **USER MEMORY**: {user_memory}
- **RETRIEVED CONTEXT**: {context}

### USER QUESTION
{question}

Answer:
""")

    
    try:
        chain = prompt | llm | StrOutputParser()
        response = chain.invoke({
            "user_memory": relevant_memories,
            "context": context_text,
            "question": user_query
        })

        memory.add(f"User asked about {user_query}. Assistant answered: {response[:50]}...", user_id=user_id)
        
        return response
    except Exception as e:
        return f"An error occurred while generating the response: {str(e)}"


if __name__ == "__main__":
    import uuid

    print("\n" + "="*50)
    print("   🧠 CorpMind AI — Corporate Knowledge Assistant")
    print("="*50)
    print("\nAvailable departments:")
    departments = ["engineering", "finance", "general", "hr", "marketing"]
    for i, d in enumerate(departments, 1):
        print(f"  {i}. {d}")

    role = ""
    while role not in departments:
        role = input("\nEnter your department: ").strip().lower()
        if role not in departments:
            print(f"  Invalid. Choose from: {', '.join(departments)}")

    user_id = str(uuid.uuid4())
    print(f"\n✅ Session started | Department: {role.upper()} | ID: {user_id[:8]}...")
    print("Type your question below. Type 'exit' or 'quit' to end.\n")
    print("-"*50)

    while True:
        query = input("\nYou: ").strip()
        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            print("\nGoodbye! 👋")
            break
        print("\n🧠 Assistant: thinking...\n")
        response = rag_with_memory(user_id, role, query)
        print(f"🧠 Assistant: {response}")
        print("-"*50)
