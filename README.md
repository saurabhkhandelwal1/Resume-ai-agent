# 🤖 AI Resume Analyzer Agent

An intelligent resume analysis agent built with **Google Gemini API**, **RAG**, **Reflection**, and **Tool Calling** — developed as part of the **Ciklum AI Academy**.

---

## What Does This Agent Do?

This agent takes your resume, analyzes it against industry best practices, and provides actionable feedback — all powered by AI with self-reflection and structured evaluation.

### Pipeline

```
📄 Load Resume
     ↓
📚 Build RAG Knowledge Base (embed best practices into FAISS)
     ↓
🔍 Retrieve Relevant Best Practices (semantic search)
     ↓
🤖 Analyze Resume (AI review using RAG context)
     ↓
🛠️ Score Resume (tool calling → clarity, impact, ATS scores)
     ↓
🪞 Reflect on Analysis (self-review for quality)
     ↓
📊 Evaluate Output (rate feedback on relevance, clarity, specificity)
     ↓
📝 Generate LinkedIn Post (optional: --with-post)
```

---

## AI Techniques Used

| Technique                                | How It's Used                                                                                                                           |
| ---------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| **RAG** (Retrieval-Augmented Generation) | Best practices are chunked, embedded with Gemini, stored in FAISS, and retrieved at query time to ground the analysis in real knowledge |
| **Reflection**                           | The agent reviews its own feedback, checking if suggestions are specific, quantifiable, and actionable — rewrites weak ones             |
| **Tool Calling**                         | Gemini function calling extracts structured scores (clarity, impact, ATS alignment) as JSON                                             |
| **Evaluation**                           | A separate evaluator rates the final output quality on relevance, clarity, and specificity                                              |

---

## Project Structure

```
resume-agent/
├── main.py                  # Orchestrates the full agent pipeline
├── rag.py                   # Embedding, FAISS indexing, and retrieval
├── reflection.py            # Self-review of AI-generated feedback
├── evaluator.py             # Scores output quality as JSON
├── post_generator.py        # Generates LinkedIn post from analysis
├── tools.py                 # Gemini function calling + handler
├── resume.txt               # Your resume (plain text)
├── data/
│   └── resume_best_practices.txt  # Knowledge base for RAG
├── architecture.mmd         # Mermaid architecture diagram
├── requirements.txt         # Python dependencies
├── .env                     # Gemini API key
└── README.md
```

---

## Setup & Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Your API Key

Get a free API key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

Create a `.env` file:

```
GEMINI_API_KEY=your-gemini-api-key-here
```

### 3. Add Your Resume

Paste your resume into `resume.txt` (plain text format).

### 4. Run the Agent

```bash
# Standard run (7 steps)
python3 main.py

# With LinkedIn post generation (8 steps)
python3 main.py --with-post
```

---

## Output

The agent prints:

1. **Resume Analysis** — Weaknesses, improvements, and a rewritten version
2. **Resume Scores** — Clarity, Impact, ATS Alignment (each out of 10)
3. **Reflection** — Self-reviewed and improved feedback
4. **Evaluation** — Quality scores for the feedback itself
5. **LinkedIn Post** _(optional)_ — A ready-to-share post about the AI optimization

---

## Technology Stack

- **Google Gemini 2.5 Flash** — LLM for analysis, reflection, and evaluation
- **Gemini Embedding-001** — Text embeddings for RAG
- **FAISS** — Vector similarity search
- **Python** — Core language
- **google-genai SDK** — Google Gemini API client
- **python-dotenv** — Environment variable loading

---

## Architecture

See [`architecture.mmd`](architecture.mmd) for the full Mermaid diagram of the agent pipeline.

---

_Built as part of the Ciklum AI Academy Engineering Track._
