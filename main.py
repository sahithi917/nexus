import os
import io
import numpy as np
from pypdf import PdfReader
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from typing import List, Optional
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure Google Generative AI
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    print("WARNING: GOOGLE_API_KEY not found in environment.")

genai.configure(api_key=api_key)

# Initialize FastAPI app
app = FastAPI(title="Nexus AI Backend")

# Model configuration
generation_config = {
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 64,
    "max_output_tokens": 8192,
}

model = genai.GenerativeModel(
    model_name="gemini-2.5-flash",
    generation_config=generation_config,
)

# --- RAG Management ---
class RAGManager:
    def __init__(self):
        self.chunks = []
        self.embeddings = []

    async def process_pdf(self, file: UploadFile):
        # Extract text from PDF
        pdf_bytes = await file.read()
        reader = PdfReader(io.BytesIO(pdf_bytes))
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        
        # Simple Chunking
        chunk_size = 1000
        overlap = 200
        new_chunks = []
        for i in range(0, len(text), chunk_size - overlap):
            new_chunks.append(text[i:i + chunk_size])
        
        # Generate Embeddings for chunks
        if new_chunks:
            response = genai.embed_content(
                model="models/text-embedding-004",
                content=new_chunks,
                task_type="retrieval_document"
            )
            self.chunks.extend(new_chunks)
            self.embeddings.extend(response['embedding'])
            print(f"Indexed {len(new_chunks)} chunks from {file.filename}")

    def query(self, user_query: str, top_k: int = 3):
        if not self.embeddings:
            return ""
        
        # Embed user query
        query_embedding = genai.embed_content(
            model="models/text-embedding-004",
            content=user_query,
            task_type="retrieval_query"
        )['embedding']
        
        # Compute Cosine Similarity
        similarities = []
        q_vec = np.array(query_embedding)
        for e_vec in self.embeddings:
            e_vec = np.array(e_vec)
            sim = np.dot(q_vec, e_vec) / (np.linalg.norm(q_vec) * np.linalg.norm(e_vec))
            similarities.append(sim)
        
        # Get top K indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        context = "\n\n".join([self.chunks[i] for i in top_indices])
        return context

rag_manager = RAGManager()

@app.post("/chat")
async def chat(
    message: str = Form(...),
    files: Optional[List[UploadFile]] = File(None)
):
    if not api_key or api_key == "YOUR_API_KEY_HERE" or api_key.strip() == "":
        return {"response": "API Key not configured."}
    
    try:
        context = ""
        content_parts = []
        
        # Process any new files (RAG for PDFs, direct for images)
        if files:
            for file in files:
                if file.content_type == "application/pdf":
                    await rag_manager.process_pdf(file)
                else:
                    # Direct multimodal for images
                    file_bytes = await file.read()
                    content_parts.append({
                        "mime_type": file.content_type,
                        "data": file_bytes
                    })
        
        # Retrieve context from RAG memory
        context = rag_manager.query(message)
        
        # Build Prompt
        system_instruction = "You are Nexus, a helpful AI assistant. "
        if context:
            system_instruction += f"Use the following provided context from uploaded documents to help answer the user question:\n\n{context}\n\n"
        
        full_prompt = f"{system_instruction}\nUser: {message}"
        content_parts.insert(0, full_prompt)
        
        response = model.generate_content(content_parts)
        return {"response": response.text}
        
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Serve static files
app.mount("/static", StaticFiles(directory="."), name="static")

@app.get("/")
async def root():
    return FileResponse("index.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
