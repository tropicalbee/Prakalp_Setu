# Prakalp Setu

Prakalp Setu is a full-stack, multilingual AI assistant designed to bridge the information gap between Indian citizens and government welfare schemes. Functioning as a conversational agent, it utilizes Retrieval-Augmented Generation (RAG) and strict agentic guardrails to digest complex government documents and explain them at a highly accessible, primary-school reading level.

The application features a voice-first architecture natively supporting 11 Indian languages, persistent cloud memory, and asynchronous streaming for low-latency responses.

## System Architecture and Data Flow

Prakalp Setu operates on a decoupled client-server architecture. The system workflow is divided into three primary pipelines:

### 1. The Voice and Input Pipeline

* **Audio Capture:** The React frontend utilizes the native browser `MediaRecorder` API to capture user audio.

* **Transcription:** The audio blob is transmitted as `FormData` to the FastAPI backend, which proxies the request to the Sarvam AI Speech-to-Text API, specifically utilizing the `saaras:v3` model optimized for Indian vernacular.

* **Translation & Routing:** The resulting transcript (or direct text input) is routed to the backend chat endpoint along with a unique `thread_id` and the user's selected language code.

### 2. The Agentic RAG Pipeline

* **Vector Retrieval:** Government schemes are embedded using HuggingFace (`all-MiniLM-L6-v2`) and stored in a local ChromaDB vector store.

* **Tool Calling:** The LangChain agent is equipped with a `create_retriever_tool`. When a user asks a question, the LLM determines if it needs to query the vector database before responding.

* **LLM Engine:** The core reasoning is powered by Groq (running Llama 3 models). The agent operates under a strict system prompt enforcing a "One Question Law" to prevent cognitive overload for the user.

### 3. State Management and Response Pipeline

* **Thread Memory:** LangGraph manages the conversational state in-memory during the active session via `MemorySaver`.

* **Asynchronous Streaming:** The LLM's response is streamed token-by-token back to the React frontend via a FastAPI `StreamingResponse`, minimizing perceived latency.

* **Persistent Storage:** Upon completion of the generation stream, the entire conversation thread is pushed to a Firebase Firestore database for permanent storage.

* **Speech Synthesis:** Once the full text payload is received, the frontend utilizes the native Web Speech API to read the response aloud in the user's selected language.

## Technology Stack

**Frontend**

* **Framework:** React.js (Vite)

* **Styling:** Tailwind CSS

* **Icons:** Lucide React

* **Voice API:** Native Web Speech API (Synthesis) & MediaRecorder (Capture)

**Backend**

* **Framework:** Python, FastAPI, Uvicorn

* **AI Framework:** LangChain, LangGraph

* **LLM Provider:** Groq

* **Vector Database:** ChromaDB

* **Embeddings:** HuggingFace (`all-MiniLM-L6-v2`)

* **Security/Rate Limiting:** SlowAPI

**External APIs & Cloud Services**

* **Speech-to-Text:** Sarvam AI

* **Database:** Firebase Admin SDK (Firestore)

## Local Development and Setup

### Prerequisites

* Node.js (v18 or higher)

* Python (3.10 or higher)

* A Groq API Key

* A Sarvam AI API Key

* A Firebase Project with Firestore enabled

### 1. Repository Setup

Clone the repository to your local machine:

```bash
git clone https://github.com/tropicalbee/Prakalp_Setu.git
cd prakalp-setu
```


## Author

[@tropicalbee](https://github.com/tropicalbee)
