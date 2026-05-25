# ─────────────────────────────────────────────────────────
# 0. IMPORTS
# ─────────────────────────────────────────────────────────
import os
import time
import json
import logging
import uuid
from typing import TypedDict, Optional

import numpy as np
import cv2
from flask import Flask, request, jsonify

# Deep Learning
import tensorflow as tf
from tensorflow.keras.models import Sequential, model_from_json
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, Flatten
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split

# LangChain / LangGraph
from langchain_community.vectorstores import PGVector
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama          # swap for ChatOpenAI if needed
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END
from operator import itemgetter

# ─────────────────────────────────────────────────────────
# 1. LOGGING & OBSERVABILITY
# ─────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("plant_assistant.log")],
)
log = logging.getLogger(__name__)


def observe(event: str, payload: dict):
    """Lightweight LLM observability: logs prompt, tokens, latency to JSON."""
    record = {"event": event, "timestamp": time.time(), **payload}
    with open("observability.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")
    log.info("[OBSERVE] %s | %s", event, payload)


# ─────────────────────────────────────────────────────────
# 2. DISEASE CLASSES  (38-class PlantVillage)
# ─────────────────────────────────────────────────────────
PLANTS = [
    "Pepper_bell_Bacterial_spot", "Pepper_bell_healthy",
    "Potato_Early_blight",        "Potato_healthy",
    "Potato_Late_blight",         "Tomato_Bacterial_Spot",
    "Tomato_Early_blight",        "Tomato_healthy",
    "Tomato_Late_blight",         "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",  "Tomato_Spider_mites",
    "Tomato_Target_Spot",         "Tomato_Mosaic_virus",
    "Tomato_YellowLeaf_Curl_Virus",
]
NUM_CLASSES = len(PLANTS)
IMG_SIZE    = 64
CONF_THRESHOLD = 0.70   # below this → route to human-review node

# ─────────────────────────────────────────────────────────
# 3. CNN MODEL  (fixed from original buggy code)
# ─────────────────────────────────────────────────────────

def build_cnn(num_classes: int) -> Sequential:
    """Build CNN. Fixes from original: correct layer names, no deprecated output_dim."""
    model = Sequential([
        Conv2D(32, (3, 3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(128, (3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(256, activation="relu"),
        Dropout(0.4),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    log.info(model.summary())
    return model


def load_dataset(base_path: str = "PlantVillage"):
    """Load & preprocess images. Returns normalised X, one-hot Y."""
    X, Y = [], []
    aug = ImageDataGenerator(
        rotation_range=20,
        horizontal_flip=True,
        zoom_range=0.2,
        width_shift_range=0.1,
        height_shift_range=0.1,
    )
    
    if not os.path.exists(base_path):
        raise FileNotFoundError(f"The dataset folder '{base_path}' was not found in {os.getcwd()}")
        
    existing_folders = [f for f in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, f))]
    
    for idx, label in enumerate(PLANTS):
        folder = os.path.join(base_path, label)
        if not os.path.exists(folder):
            # Attempt to find a folder with a similar name (handling Kaggle's double/triple underscores)
            similar = [f for f in existing_folders if f.replace("_", "").lower() == label.replace("_", "").lower()]
            if similar:
                folder = os.path.join(base_path, similar[0])
                log.info("Mapped class '%s' to existing folder '%s'", label, similar[0])
            else:
                log.warning("Folder not found: %s — skipping", folder)
                continue
        for fname in os.listdir(folder):
            fpath = os.path.join(folder, fname)
            img = cv2.imread(fpath)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            X.append(img)
            Y.append(idx)
    X = np.array(X, dtype="float32") / 255.0
    Y = to_categorical(np.array(Y), num_classes=NUM_CLASSES)
    log.info("Dataset loaded: X=%s  Y=%s", X.shape, Y.shape)
    return X, Y


def train_and_save(base_path: str = "PlantVillage"):
    X, Y = load_dataset(base_path)
    X_train, X_val, Y_train, Y_val = train_test_split(
        X, Y, test_size=0.2, random_state=42, shuffle=True
    )
    model = build_cnn(NUM_CLASSES)
    os.makedirs("model", exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint("model/best_cnn.h5", save_best_only=True),
    ]
    model.fit(
        X_train, Y_train,
        batch_size=32,
        epochs=30,
        validation_data=(X_val, Y_val),
        callbacks=callbacks,
        verbose=2,
    )
    # Save architecture + weights
    with open("model/cnn_architecture.json", "w") as f:
        f.write(model.to_json())
    model.save_weights("model/cnn_weights.weights.h5")
    log.info("Model saved to model/")
    return model


def load_model() -> Sequential:
    """Load trained model from disk."""
    with open("model/cnn_architecture.json") as f:
        model = model_from_json(f.read())
    model.load_weights("model/cnn_weights.weights.h5")
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def predict_disease(model: Sequential, image_array: np.ndarray) -> tuple[str, float]:
    """Run CNN inference. Returns (disease_label, confidence)."""
    img = cv2.resize(image_array, (IMG_SIZE, IMG_SIZE)).astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    t0 = time.time()
    probs = model.predict(img, verbose=0)[0]
    latency_ms = (time.time() - t0) * 1000
    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    label = PLANTS[idx]
    observe("cnn_inference", {"label": label, "confidence": confidence, "latency_ms": latency_ms})
    return label, confidence


# ─────────────────────────────────────────────────────────
# 4. KNOWLEDGE BASE  (document ingestion → pgVector)
# ─────────────────────────────────────────────────────────

PG_CONNECTION = os.getenv(
    "PGVECTOR_CONNECTION",
    "postgresql+psycopg2://user:password@localhost:5432/plant_db",
)
COLLECTION_NAME = "plant_disease_kb"

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )


def ingest_knowledge_base(docs_path: str = "knowledge_base/"):
    """
    Ingest plant pathology documents into pgVector.
    Place .txt / .md disease knowledge files in knowledge_base/ folder.
    Each file should cover: symptoms, causes, treatment, prevention for one disease.
    """
    log.info("Ingesting knowledge base from %s …", docs_path)
    if not os.path.exists(docs_path):
        log.warning("Directory '%s' not found. Creating it.", docs_path)
        os.makedirs(docs_path, exist_ok=True)
        log.warning("Please add some .txt files to '%s' and run ingest again.", docs_path)
        return None
        
    loader = DirectoryLoader(docs_path, glob="**/*.txt", loader_cls=TextLoader)
    docs = loader.load()
    if not docs:
        log.warning("No .txt documents found in '%s'. Please add some documents.", docs_path)
        return None
        
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    embeddings = get_embeddings()
    vectorstore = PGVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        connection_string=PG_CONNECTION,
    )
    log.info("Ingested %d chunks into pgVector.", len(chunks))
    observe("kb_ingestion", {"chunks": len(chunks), "docs": len(docs)})
    return vectorstore


def get_vectorstore() -> PGVector:
    """Connect to existing pgVector collection."""
    return PGVector(
        collection_name=COLLECTION_NAME,
        connection_string=PG_CONNECTION,
        embedding_function=get_embeddings(),
    )


# ─────────────────────────────────────────────────────────
# 5. LLM TREATMENT RECOMMENDATION  (LangChain chain)
# ─────────────────────────────────────────────────────────

TREATMENT_PROMPT = ChatPromptTemplate.from_template(
    """You are an expert agronomist AI assistant. A farmer's leaf image has been
analysed by a deep learning model and the detected disease is: {disease}.

Use ONLY the following retrieved knowledge to answer. Do not hallucinate.

--- RETRIEVED CONTEXT ---
{context}
--- END CONTEXT ---

Provide a structured response with:
1. Disease Overview (2-3 sentences)
2. Immediate Treatment Steps (numbered list)
3. Recommended Pesticides / Organic Remedies
4. Prevention for Next Season
5. Confidence Note: The CNN model was {confidence_pct}% confident.

Be concise, practical, and farmer-friendly."""
)

def build_rag_chain(vectorstore: PGVector):
    """Returns a LangChain RAG chain: retrieve → prompt → LLM → parse."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    llm = ChatOllama(model="llama3.2")   # swap: ChatOpenAI(model="gpt-4o-mini")
    chain = (
        {
            "context": itemgetter("disease") | retriever | format_docs,
            "disease": lambda x: x["disease"],
            "confidence_pct": lambda x: x["confidence_pct"],
        }
        | TREATMENT_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain


def run_llm_recommendation(chain, disease: str, confidence: float) -> str:
    t0 = time.time()
    result = chain.invoke({
        "disease": disease,
        "confidence_pct": round(confidence * 100, 1),
    })
    latency_ms = (time.time() - t0) * 1000
    # Count tokens approximately (4 chars ≈ 1 token)
    approx_tokens = len(result) // 4
    observe("llm_inference", {
        "disease": disease,
        "approx_tokens": approx_tokens,
        "latency_ms": latency_ms,
    })
    return result


# ─────────────────────────────────────────────────────────
# 6. LANGGRAPH  — Agentic DAG Orchestration
# ─────────────────────────────────────────────────────────
#
#  ┌──────────────┐
#  │  image_input │
#  └──────┬───────┘
#         ▼
#  ┌──────────────┐      confidence < 0.70
#  │  cnn_predict │ ───────────────────────► [human_review]
#  └──────┬───────┘
#         │  confidence ≥ 0.70
#         ▼
#  ┌─────────────────┐
#  │  rag_retrieve   │  ← semantic search in pgVector
#  └──────┬──────────┘
#         ▼
#  ┌────────────────────┐
#  │  llm_recommend     │  ← LangChain RAG chain
#  └──────┬─────────────┘
#         ▼
#       [END]


class PipelineState(TypedDict):
    """Shared state flowing through every LangGraph node."""
    image_array:    np.ndarray
    disease_label:  Optional[str]
    confidence:     Optional[float]
    recommendation: Optional[str]
    review_flag:    bool
    request_id:     str
    error:          Optional[str]


def make_graph(cnn_model: Sequential, rag_chain) -> StateGraph:

    def node_cnn_predict(state: PipelineState) -> PipelineState:
        """Node 1: Run CNN inference."""
        log.info("[%s] Node: cnn_predict", state["request_id"])
        try:
            label, conf = predict_disease(cnn_model, state["image_array"])
            state["disease_label"] = label
            state["confidence"]    = conf
            state["review_flag"]   = conf < CONF_THRESHOLD
        except Exception as e:
            state["error"] = str(e)
            state["review_flag"] = True
        return state

    def node_rag_retrieve_and_respond(state: PipelineState) -> PipelineState:
        """Node 2: Retrieve from pgVector + generate LLM recommendation."""
        log.info("[%s] Node: rag_retrieve  disease=%s  conf=%.2f",
                 state["request_id"], state["disease_label"], state["confidence"])
        try:
            rec = run_llm_recommendation(rag_chain, state["disease_label"], state["confidence"])
            state["recommendation"] = rec
        except Exception as e:
            state["error"] = str(e)
            state["recommendation"] = "LLM unavailable. Please consult a local agronomist."
        return state

    def node_human_review(state: PipelineState) -> PipelineState:
        """Node 3 (fallback): Low-confidence or error → flag for human review."""
        log.warning("[%s] Node: human_review  conf=%s  error=%s",
                    state["request_id"], state["confidence"], state["error"])
        state["recommendation"] = (
            f"⚠️ Low-confidence prediction ({round((state.get('confidence') or 0)*100, 1)}%). "
            "This image has been flagged for expert agronomist review. "
            f"Preliminary class: {state.get('disease_label', 'Unknown')}."
        )
        return state

    def route_after_cnn(state: PipelineState) -> str:
        """Conditional edge: confident → RAG node, uncertain → human review."""
        return "human_review" if state["review_flag"] else "rag_retrieve"

    # Build the DAG
    graph = StateGraph(PipelineState)
    graph.add_node("cnn_predict",  node_cnn_predict)
    graph.add_node("rag_retrieve", node_rag_retrieve_and_respond)
    graph.add_node("human_review", node_human_review)

    graph.set_entry_point("cnn_predict")
    graph.add_conditional_edges("cnn_predict", route_after_cnn, {
        "rag_retrieve": "rag_retrieve",
        "human_review": "human_review",
    })
    graph.add_edge("rag_retrieve", END)
    graph.add_edge("human_review", END)

    return graph.compile()


# ─────────────────────────────────────────────────────────
# 7. FLASK REST API  (OWASP-aligned secure design)
# ─────────────────────────────────────────────────────────

app = Flask(__name__)
_pipeline = None   # lazy-loaded once on first request


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        log.info("Loading CNN model and vector store …")
        cnn   = load_model()
        vs    = get_vectorstore()
        chain = build_rag_chain(vs)
        _pipeline = make_graph(cnn, chain)
    return _pipeline


def _validate_image(file) -> tuple[Optional[np.ndarray], Optional[str]]:
    """OWASP: validate content-type, size, decodability."""
    ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp"}
    MAX_BYTES    = 5 * 1024 * 1024  # 5 MB

    if file.mimetype not in ALLOWED_MIME:
        return None, f"Unsupported media type: {file.mimetype}"
    data = file.read()
    if len(data) > MAX_BYTES:
        return None, "File too large (max 5 MB)"
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None, "Could not decode image"
    return img, None


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Body: multipart/form-data  →  field: image (leaf photo)
    Returns JSON: { disease, confidence, recommendation, review_flag, request_id }
    """
    if "image" not in request.files:
        return jsonify({"error": "No image field in request"}), 400

    img, err = _validate_image(request.files["image"])
    if err:
        return jsonify({"error": err}), 422

    req_id = str(uuid.uuid4())
    observe("api_request", {"request_id": req_id})

    try:
        pipeline = get_pipeline()
        initial_state: PipelineState = {
            "image_array":    img,
            "disease_label":  None,
            "confidence":     None,
            "recommendation": None,
            "review_flag":    False,
            "request_id":     req_id,
            "error":          None,
        }

        final_state = pipeline.invoke(initial_state)

        return jsonify({
            "request_id":     req_id,
            "disease":        final_state["disease_label"],
            "confidence":     round((final_state["confidence"] or 0) * 100, 2),
            "recommendation": final_state["recommendation"],
            "review_flag":    final_state["review_flag"],
            "error":          final_state.get("error"),
        })
    except Exception as e:
        log.exception("Pipeline error on request %s", req_id)
        return jsonify({"error": f"Server initialization or pipeline error: {str(e)}"}), 500


@app.route("/ingest", methods=["POST"])
def ingest():
    """POST /ingest  →  Trigger knowledge-base re-ingestion from knowledge_base/ folder."""
    try:
        ingest_knowledge_base()
        return jsonify({"status": "ok", "message": "Knowledge base ingested into pgVector."})
    except Exception as e:
        log.exception("Ingestion failed")
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model": "plant-disease-rag-v2"})


# ─────────────────────────────────────────────────────────
# 8. ENTRY POINT
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "train":
        # ── Training mode ──────────────────────────────────
        log.info("=== Training mode ===")
        train_and_save(base_path="PlantVillage")

    elif len(sys.argv) > 1 and sys.argv[1] == "ingest":
        # ── Knowledge-base ingestion ────────────────────────
        log.info("=== Knowledge base ingestion ===")
        ingest_knowledge_base(docs_path="knowledge_base/")

    elif len(sys.argv) > 1 and sys.argv[1] == "predict":
        # ── Local CLI Prediction Mode (Replaces test_api.py) ────
        if len(sys.argv) < 3:
            print("❌ Please provide an image path. Usage: python main.py predict <image_path>")
            sys.exit(1)
            
        # Suppress verbose logging for a clean, user-friendly terminal output
        logging.getLogger().setLevel(logging.ERROR)
        import warnings
        warnings.filterwarnings("ignore")

        image_path = sys.argv[2]
        
        if not os.path.exists(image_path):
            print(f"❌ Error: The file '{image_path}' does not exist.")
            print("💡 Tip: Try dragging and dropping the image file directly into the terminal to get the exact path!")
            sys.exit(1)
            
        print(f"\n🚀 Analyzing '{image_path}' locally. Please wait...")
        start_time = time.time()
        
        img = cv2.imread(image_path)
        if img is None:
            print(f"❌ Error: Could not read image '{image_path}'.")
            sys.exit(1)
            
        try:
            pipeline = get_pipeline()
            initial_state: PipelineState = {
                "image_array":    img,
                "disease_label":  None,
                "confidence":     None,
                "recommendation": None,
                "review_flag":    False,
                "request_id":     str(uuid.uuid4()),
                "error":          None,
            }
            final_state = pipeline.invoke(initial_state)
            
            elapsed = round(time.time() - start_time, 2)
            
            # Formatted, user-friendly output
            print("\n" + "="*70)
            print(" 🌱  PLANT DISEASE ASSISTANT RESULTS  🌱".center(70))
            print("="*70)
            print(f" 📁 Image Path      : {image_path}")
            
            if final_state.get("error"):
                print(f" ❌ Error           : {final_state['error']}")
            else:
                conf = round((final_state["confidence"] or 0) * 100, 2)
                print(f" 🦠 Predicted Class : {final_state['disease_label'].replace('_', ' ')}")
                print(f" 🔍 Confidence      : {conf}%")
                print(f" 🚩 Human Review    : {'Yes ⚠️' if final_state['review_flag'] else 'No ✅'}")
                print("-" * 70)
                print(" 📝 RECOMMENDATION:\n")
                print(final_state["recommendation"].strip())
            print("="*70)
            print(f" ⏱️  Completed in {elapsed} seconds.\n")
            
        except Exception as e:
            print(f"\n❌ Error running prediction: {e}")

    else:
        # ── API server mode (default) ───────────────────────
        log.info("=== Starting Flask API on port 5000 ===")
        app.run(host="0.0.0.0", port=5000, debug=False)
