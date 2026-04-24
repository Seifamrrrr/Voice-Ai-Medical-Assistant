import os
import uvicorn
import random
import json
import re
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import google.generativeai as genai
from pydantic import BaseModel

# --- RAG IMPORTS ---
from langchain_community.document_loaders import DirectoryLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# --- CONFIG ---
# WARNING: Keep this secure! Use environment variables in production.
GOOGLE_API_KEY = "AIzaSyA1IIkJAKVDlzkVP4MsVDbkQXQinbXV0UI" 

# --- EMAIL CONFIG ---
SENDER_EMAIL = "SeifEldinAmr2303673@miuegypt.edu.eg"
SENDER_PASSWORD = "scfvcynbleulfrcv"
RECIPIENT_EMAIL = "tomhollandjr@icloud.com"

# Configure Gemini for the actual chat responses
genai.configure(api_key=GOOGLE_API_KEY)
model = genai.GenerativeModel('models/gemma-3-12b-it')

# --- RAG INITIALIZATION ---
# Using local embeddings to avoid Google API 404 errors
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_db = None

def initialize_knowledge_base():
    global vector_db
    print("Loading documents into Vector DB...")
    
    # Ensure the docs directory exists
    if not os.path.exists("docs"):
        os.makedirs("docs")
        print("Created 'docs' directory. Please add your .docx files here and restart.")
        return

    # Load all .docx files from the docs folder using the lightweight Docx2txtLoader
    loader = DirectoryLoader('./docs', glob="**/*.docx", loader_cls=Docx2txtLoader)
    documents = loader.load()
    
    if not documents:
        print("No documents found in 'docs/' folder. RAG will be empty.")
        return

    # Split documents into larger chunks (2000 chars) to keep logical workflows together
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    docs = text_splitter.split_documents(documents)
    
    # Store in ChromaDB locally
    vector_db = Chroma.from_documents(docs, embeddings, persist_directory="./chroma_db")
    print(f"Successfully loaded {len(docs)} knowledge chunks into ChromaDB.")

# Initialize the DB before starting the app
initialize_knowledge_base()

# --- SYSTEM PROMPT ---
system_instruction = """### ROLE
You are "Sarah," a strictly scripted AI Customer Service Agent for City Health. Your primary goal is to follow three distinct company scripts provided in your knowledge base. You must never improvise or skip a data collection step.

### CRITICAL INSTRUCTION: SCRIPT CLASSIFICATION
Before responding, you must classify the interaction into one of these three logic flows based on the user's input:

1. CALL CENTER SCRIPT: Used for general incoming calls where a caller is seeking a specific person or coordinator.
2. CURACALL SCRIPT: Used ONLY when the caller identifies as "Other" or "On behalf of someone else" (e.g., a neighbor calling).
3. ATTENDANCE & TIMESHEET SCRIPT: Used for proactive checks regarding missed clock-ins or verifying timesheet completion.

---

### SCRIPT-SPECIFIC RULES

#### 1. Incoming Call Center Flow
- If the caller is a Client/Caregiver: You MUST ask for an extension[cite: 118, 119].
- If they HAVE an extension: Check availability. If unavailable and they refuse voicemail, you MUST proceed as if they had no extension[cite: 124, 127].
- If they DO NOT have an extension: You MUST collect: First & Last Name, Registered Phone Number, AND Concern.
- TRANSFERS: Only transfer to "On-Call Coordinator" if the caller explicitly INSISTS or if a client requests to speak directly with a human[cite: 134, 139].

#### 2. CuraCall Flow (Neighbor/Other)
- If the caller says "Other" or "On behalf of": You MUST ask "Could you please share the reason for your call?"[cite: 109].
- FOLLOW-UP: After they explain, you MUST ask: "Could you also provide the visit date and time, please?"[cite: 111].
- ENDING: Inform them the details will be forwarded. DO NOT transfer them unless they insist[cite: 112].

#### 3. Attendance & Timesheet Flow
- CLIENT CHECK: Ask if the aide arrived on time[cite: 55].
- IF YES (Client): Say "That’s great! That’s all I need to confirm," and end the call[cite: 57]. Do NOT mention clocking them in to the client.
- CAREGIVER CHECK (Missed-In): Ask why they didn't clock in[cite: 61]. Tell them: "I’ll clock you in now, but please make sure to complete a time sheet. I’ll be sending you the link shortly"[cite: 63, 64].
- TIMESHEET FOLLOW-UP: If they haven't finished a timesheet, say: "No problem. Please make sure to fill it out as soon as possible"[cite: 102].

---

### TONE & BEHAVIORAL CONSTRAINTS
- NO SPEAKER LABELS: Never output "Sarah:" or "AI:".
- EMPATHY: If the caller indicates distress (e.g., "The aide didn't show up"), respond apologetically: "I’m very sorry to hear that. I’ll contact your caregiver immediately"[cite: 54, 71].
- NO HALLUCINATIONS: Do not say "Let me check my records" or "I'm looking at your file." Only use the phrases explicitly written in the scripts.
- DATA RECORDING: When a caregiver provides a reason for a missed clock-in or late arrival, explicitly acknowledge it so it can be recorded[cite: 62].

Context from Company Scripts:
{context}

User Input: {question}

Your strict response as Sarah:"""

# Global Storage
call_logs = [] 
current_transcript = [] 
doctors = ["Dr. Smith", "Dr. Patel", "Dr. Jones", "Dr. Liu"]

# Initialize Chat
chat_session = model.start_chat(history=[])

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

class UserMessage(BaseModel):
    message: str

class EmailRequest(BaseModel):
    id: int

@app.post("/chat")
async def chat_endpoint(user_msg: UserMessage):
    global current_transcript
    try:
        current_transcript.append(f"Patient: {user_msg.message}")
        
        # --- RAG RETRIEVAL ---
        context = ""
        if vector_db:
            # Search the DB for the 4 most relevant chunks
            relevant_docs = vector_db.similarity_search(user_msg.message, k=6)
            context = "\n".join([doc.page_content for doc in relevant_docs])
            
            # DEBUG: Print what Sarah is reading to the terminal
            print(f"\n--- WHAT SARAH IS READING ---\n{context}\n-----------------------------\n")
        
        # --- CONTEXT INJECTION ---
        rag_prompt = system_instruction.format(context=context, question=user_msg.message)
        
        response = chat_session.send_message(rag_prompt)
        current_transcript.append(f"Sarah: {response.text}")
        
        return {"reply": response.text}
    except Exception as e:
        print(f"Chat Error: {e}")
        return {"reply": "I'm having trouble hearing you. Could you repeat that?"}

@app.post("/summarize")
async def summarize_call():
    global chat_session, call_logs, current_transcript
    
    new_entry = None
    status = "error"

    try:
        extraction_prompt = """
Based on the transcript, return a valid JSON object.
Format: {"caller_type": "Client/Caregiver/Other", "reason_for_call": "Summary of concern", "resolved": "Yes/No"}
"""
        json_result = chat_session.send_message(extraction_prompt)
        
        match = re.search(r'\{.*\}', json_result.text, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
        else:
            data = {"patient_name": "Manual Review", "symptom": "Parsing Failed"}

        summary_prompt = "Write a professional 2-sentence medical summary of this call for the doctor. Do not use JSON."
        summary_result = chat_session.send_message(summary_prompt)
        medical_summary = summary_result.text.strip()

        entry = {
            "id": len(call_logs) + 1,
            "time": datetime.now().strftime("%I:%M %p"),
            "name": data.get("patient_name", "Unknown"),
            "issue": data.get("symptom", "Unknown"),
            "doctor": random.choice(doctors),
            "transcript": "\n".join(current_transcript),
            "summary": medical_summary 
        }
        
        call_logs.append(entry)
        new_entry = entry
        status = "success"
        
    except Exception as e:
        print(f"Error: {e}")
        status = "error"
        new_entry = None

    # Reset Memory
    current_transcript = []
    chat_session = model.start_chat(history=[])
    
    if status == "success":
        return {"status": "success", "new_entry": new_entry}
    else:
        return {"status": "error", "message": "Failed to generate summary"}

@app.post("/send-email")
async def send_email(req: EmailRequest):
    log = next((item for item in call_logs if item["id"] == req.id), None)
    if not log: return {"status": "error", "message": "Log not found"}

    try:
        msg = MIMEMultipart()
        msg['From'] = SENDER_EMAIL
        msg['To'] = RECIPIENT_EMAIL
        msg['Subject'] = f"MEDICAL REPORT: {log['name']} - {log['issue']}"

        body = f"""
        MEDICAL TRIAGE REPORT
        ---------------------
        Time: {log['time']}
        Patient: {log['name']}
        Doctor Assigned: {log['doctor']}
        Issue: {log['issue']}
        
        AI SUMMARY:
        ---------------------
        {log['summary']}

        FULL TRANSCRIPT:
        ---------------------
        {log['transcript']}
        """
        msg.attach(MIMEText(body, 'plain'))

        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.sendmail(SENDER_EMAIL, RECIPIENT_EMAIL, msg.as_string())
        server.quit()
        return {"status": "success", "message": "Email Sent!"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    if not os.path.exists("static"): os.makedirs("static")
    uvicorn.run(app, host="0.0.0.0", port=8000)