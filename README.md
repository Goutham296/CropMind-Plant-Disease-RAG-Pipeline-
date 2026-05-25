# RAG-Augmented Plant Disease Assistant

An AI-powered assistant for identifying plant diseases and providing expert treatment recommendations. The pipeline uses a LangGraph DAG to orchestrate a CNN for image prediction, a pgVector RAG pipeline for treatment retrieval, and an LLM for reasoning.

## Features
- **CNN Prediction**: Classifies plant diseases from leaf images (using the 38-class PlantVillage dataset).
- **RAG Pipeline**: Retrieves relevant context from local knowledge files via pgVector.
- **LLM Recommendation**: Provides actionable treatments via LangChain and Ollama (or OpenAI).
- **Human Review Fallback**: Dynamically routes low-confidence predictions to expert review.
- **Flask REST API**: A structured interface for predictions and knowledge-base ingestion.

## Usage

### 1. Train the CNN Model
```bash
python main.py train
```
*(Requires a `PlantVillage` dataset folder with images)*

### 2. Ingest Knowledge Base
```bash
python main.py ingest
```
*(Requires `.txt` or `.md` files detailing symptoms/treatments in the `knowledge_base/` folder and an active PostgreSQL connection)*

### 3. Start the API Server
```bash
python main.py
```
The Flask server will start by default on `http://localhost:5000`.

### 4. Test a Specific Leaf Image
To test a specific leaf image locally (without starting the server), run:
```bash
python main.py predict <path_to_image>
```
