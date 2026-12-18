# MediGuide AI — Unified Clinical Triage, Nutrition & Safe Pharmacist Platform

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-ES6-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-SapBERT-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-MobileNetV2-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Random_Forest-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini_2.5_Flash-Vision_OCR-4285F4?style=for-the-badge&logo=google&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-Qwen_LLM-F55036?style=for-the-badge)

**MediGuide AI** is an all-in-one intelligent healthcare hub that unifies early chronic disease screening, personalized clinical nutrition planning, and multi-agent prescription analysis into a single low-latency web platform. Instead of relying on an unconstrained general-purpose LLM, MediGuide AI routes each clinical task to a dedicated, domain-trained model backed by deterministic safety guardrails and safe abstention.

---

## Core Modules & Architecture

1. **Multi-Agent Pharmacist & Prescription OCR (`src/` & `src/agents/`)**
   - **Agent 1 — OCR Specialist (`src/ocr_engine.py`):** Compresses handwritten prescription uploads (`1024×1024`) and uses **Gemini 2.5 Flash Vision** with strict JSON schema prompting to extract up to 3 real Indian commercial brand hypotheses (`OR`-separated), strength, dosage form, and instructions.
   - **Agent 2 — Pharmacist AI (`src/semantic_engine.py` & `src/safety_gate.py`):** Performs GPU-accelerated (**Apple MPS / CUDA / CPU**) hybrid retrieval combining **768-D SapBERT** dense cosine similarity with **RapidFuzz** lexical scoring, validated by a deterministic **Safety Gate** (dosage-form mismatch blocker, brand override, and salt verification).
   - **Agent 4 — Multi-Tier Web Fallback (`src/agents/tools.py`):** Triggers automatically when a prescribed drug is absent from the local registry, cascading through **Serper Google Search API → OpenFDA API → NIH RxNorm API → Wikipedia API → Safe Fallback**, with Regex scrubbing to strip e-pharmacy ad spam.
   - **Agent 3 — Cost Optimizer (`src/topsis_engine.py`):** Filters verified local drugs by exact `salt_composition`, enforces matching dosage form (`tab`, `cap`, `inj`, `syrup/suspension`), deduplicates entries, and returns up to 3 strictly cheaper generic alternatives. When no verified cheaper substitute exists (or pricing is unavailable), the system safely abstains with `"No cheaper alternatives available"`.

2. **Machine Learning Diagnostic Engines (`backend/diagnostic_engine.py`)**
   - **Cardiology Risk Screening:** Scikit-learn **Random Forest Classifier** (`notebook/heart-deases.ipynb`) predicting cardiovascular risk from clinical vitals and biomarkers.
   - **Endocrinology (PCOS) Screening:** Scikit-learn **Random Forest Classifier** (`notebook/pcos-predicter.ipynb`) evaluating hormonal, metabolic, and anthropometric indicators.

3. **Deep Learning Dermatology Engine (`backend/diagnostic_engine.py`)**
   - **Skin Lesion Triage:** Deep learning experimentation (`notebook/skin-cancer-prediction.ipynb`) and production transfer-learned **MobileNetV2 CNN** (`notebook/mobilenetv2skin-cancer.ipynb`) with `224×224` preprocessing classifying dermoscopic images across 7 skin lesion classes.

4. **Clinical Diet Planner AI (`backend/diet_planner.py`)**
   - Computes deterministic **BMR & TDEE** caloric targets in Python, generates tailored clinical meal plans via **Groq API (Qwen LLM)**, and validates structured JSON output using Regex extraction.

---

## Datasets, Training Notebooks & Vector Embedding Artifacts

Large raw datasets, `.npy` vector matrices, and trained model binaries are excluded from version control via `.gitignore`. Download or generate them and place them in the exact paths listed below before launching the server.

| Module | Dataset / Artifact Name | Training Notebook / Generator | Format & Role | Target Local Path |
| :--- | :--- | :--- | :--- | :--- |
| **Pharmacological Registry** | **Indian Medicines Master Registry** *(CDSCO / PMBJP merged catalog)* | Master CSV Catalog | CSV (`product_name`, `salt_composition`, `product_price`, `product_manufactured`, `sub_category`) | `data/master_registry/medicines.csv` |
| **Biomedical Vector Embeddings** | **`sapbert_embeddings.npy`** *(768-D Dense Vector Matrix)* | `scripts/generate_embeddings.py` using **`cambridgeltl/SapBERT-from-PubMedBERT-fulltext`** | NumPy `.npy` matrix `(N, 768)` L2-normalized at runtime for `torch.matmul` cosine search | `data/master_registry/sapbert_embeddings.npy` |
| **Cardiology (ML)** | **Heart Failure Prediction Dataset** *(Kaggle)* | `notebook/heart-deases.ipynb` | Tabular CSV trained on Kaggle/Colab → exported Random Forest weights | `models/` *(loaded by `diagnostic_engine.py`)* |
| **Endocrinology (ML)** | **Polycystic Ovary Syndrome (PCOS) Dataset** *(Kaggle)* | `notebook/pcos-predicter.ipynb` | Tabular CSV trained on Kaggle/Colab → exported Random Forest weights | `models/` *(loaded by `diagnostic_engine.py`)* |
| **Dermatology (DL)** | **Skin Cancer MNIST: HAM10000** *(Kaggle / Harvard Dataverse)* | `notebook/skin-cancer-prediction.ipynb` & `notebook/mobilenetv2skin-cancer.ipynb` | 10,015 dermoscopic images across 7 classes → exported MobileNetV2 weights | `models/` *(loaded by `diagnostic_engine.py`)* |

---

## Full Project File Structure

```text
MediGuide-AI/
├── app.py                                   # FastAPI entry point, REST routes, CORS & NaN JSON sanitizer
├── requirements.txt                         # Complete Python dependency list
├── .env                                     # Secret API keys (GEMINI, GROQ, SERPER) — do not commit
├── .gitignore                               # Excludes .venv, .env, large CSVs, .npy vectors & model weights
├── README.md                                # Project documentation
│
├── backend/
│   ├── diagnostic_engine.py                 # Loads & serves Heart RF, PCOS RF (joblib) & Skin MobileNetV2 (TF)
│   └── diet_planner.py                      # BMR/TDEE metabolic math + Groq Qwen LLM + Regex JSON parser
│
├── src/
│   ├── ocr_engine.py                        # Agent 1: Pillow 1024px compression + Gemini 2.5 Flash Vision OCR
│   ├── semantic_engine.py                   # Agent 2: SapBERT 768-D GPU vector search + RapidFuzz hybrid ranker
│   ├── safety_gate.py                       # Deterministic clinical safety checks (dosage form, salt & brand verify)
│   ├── topsis_engine.py                     # Agent 3: Exact-salt, same-form, strictly cheaper generic ranker
│   └── agents/
│       ├── main_chat.py                     # Multi-agent supervisor workflow & final report assembler
│       └── tools.py                         # Tool wrappers + Agent 4 multi-tier web fallback (Serper/FDA/RxNorm/Wiki)
│
├── notebook/                                # Kaggle / Colab training notebooks (2 ML + 2 DL)
│   ├── heart-deases.ipynb                   # ML: Cardiology Random Forest training & evaluation
│   ├── pcos-predicter.ipynb                 # ML: Endocrinology (PCOS) Random Forest training & evaluation
│   ├── skin-cancer-prediction.ipynb         # DL: Skin lesion classification baseline & preprocessing notebook
│   └── mobilenetv2skin-cancer.ipynb         # DL: MobileNetV2 transfer-learning CNN training on HAM10000
│
├── scripts/
│   └── generate_embeddings.py               # Offline script to encode medicines.csv -> sapbert_embeddings.npy
│
├── data/
│   ├── master_registry/
│   │   ├── medicines.csv                    # Master pharmaceutical dataset (excluded from Git if >100MB)
│   │   └── sapbert_embeddings.npy           # Precomputed 768-D SapBERT embeddings (generated locally)
│   └── test_images/
│       └── sample_prescription.jpg          # Sample prescription for standalone CLI testing
│
├── models/                                  # Exported trained model artifacts loaded by backend/diagnostic_engine.py
│   ├── heart_model.pkl                      # Trained Cardiology Random Forest model (joblib)
│   ├── pcos_model.pkl                       # Trained PCOS Random Forest model (joblib)
│   └── skin_mobilenetv2.h5                  # Trained Dermatology MobileNetV2 CNN weights (TensorFlow/Keras)
│
├── templates/
│   └── index.html                           # Responsive clinical web dashboard (Jinja2 template)
│
├── static/
│   ├── styles.css                           # Dashboard styling and layout rules
│   └── script.js                            # Frontend JavaScript (async API calls, uploads & DOM rendering)
│
└── uploads/                                 # Temporary runtime directory for uploaded prescription & skin images
```

---

## Step-by-Step Setup & Connection Procedure

### 1. Clone the Repository & Create a Virtual Environment

```bash
git clone [https://github.com/Chitra-ai-coder/MediGuide-AI.git](https://github.com/Chitra-ai-coder/MediGuide-AI.git)
cd MediGuide-AI

# Create and activate Python virtual environment
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** `scikit-learn` (for unpickling `joblib` models), `uvicorn[standard]` (ASGI server), `jinja2` (HTML templates), and `python-multipart` (FastAPI file uploads) are included in `requirements.txt` because they are required at runtime under the hood.

### 3. Configure API Keys (`.env`)

Create a `.env` file in the root directory and add your API keys:

```env
GEMINI_API_KEY=your_google_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here
SERPER_API_KEY=your_serper_dev_api_key_here
```

- **`GEMINI_API_KEY`** → Loaded by `src/ocr_engine.py` (`gemini-2.5-flash`).
- **`GROQ_API_KEY`** → Loaded by `backend/diet_planner.py` (Qwen LLM).
- **`SERPER_API_KEY`** → Loaded by `src/agents/tools.py` (Agent 4 Tier-1 Google Search fallback).

### 4. Connect the Medicine Dataset & Generate SapBERT Embeddings

1. Place the master medicine CSV at:
   ```text
   data/master_registry/medicines.csv
   ```
   Ensure it contains the columns: `product_name`, `salt_composition`, `product_price`, `product_manufactured`, and `sub_category`.

2. Run the offline embedding script to download `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` and generate `sapbert_embeddings.npy`:
   ```bash
   python scripts/generate_embeddings.py
   ```
   - This encodes every medicine in `data/master_registry/medicines.csv` into a `(N, 768)` vector matrix saved at `data/master_registry/sapbert_embeddings.npy`.
   - At runtime, `src/semantic_engine.py` loads both `medicines.csv` and `sapbert_embeddings.npy` onto Apple Silicon (`mps`), NVIDIA (`cuda`), or `cpu`, while `src/topsis_engine.py` reads `medicines.csv` to filter and rank cheaper generics.

### 5. Train & Connect the ML & DL Models

1. Open and run the training notebooks inside `notebook/` on **Kaggle** or **Google Colab** (GPU recommended for DL):
   - **ML — Cardiology:** `notebook/heart-deases.ipynb` on the **Heart Failure Prediction Dataset** → export with `joblib.dump()`
   - **ML — Endocrinology (PCOS):** `notebook/pcos-predicter.ipynb` on the **Polycystic Ovary Syndrome (PCOS) Dataset** → export with `joblib.dump()`
   - **DL — Dermatology:** `notebook/skin-cancer-prediction.ipynb` & `notebook/mobilenetv2skin-cancer.ipynb` on **Skin Cancer MNIST: HAM10000** → export MobileNetV2 weights with `model.save()`
2. Place the exported model files (and any saved scalers/encoders) inside the `models/` directory matching the exact file paths referenced in `backend/diagnostic_engine.py`.

### 6. Verify Individual Modules (Optional CLI Sanity Checks)

Before launching the full web server, you can test the pharmaceutical agents independently:

```bash
# Test Agent 1 (Gemini Vision OCR)
python src/ocr_engine.py

# Test Agent 2 (SapBERT + RapidFuzz Hybrid Search)
python src/semantic_engine.py

# Test Full Multi-Agent Pharmacist Pipeline
python src/agents/main_chat.py
```

### 7. Launch the Full Application

Start the FastAPI server using Uvicorn from the project root:

```bash
uvicorn app:app --reload
```

Open your browser and navigate to:
```text
[http://127.0.0.1:8000](http://127.0.0.1:8000)
```

---

## Safety & Abstention Principles

- **Safe Abstention & Medicine Working Fallback (`src/agents/tools.py` & `src/agents/main_chat.py`):** If no strictly cheaper, exact-salt, matching-dosage-form generic exists in `medicines.csv`—or if a prescribed brand is absent locally and resolved via **Agent 4's multi-tier web fallback** (Serper Google Search → OpenFDA → NIH RxNorm → Wikipedia)—MediGuide AI refuses to fabricate prices or faulty substitutes (`"No cheaper alternatives available"`). Instead, it returns the **medicine's name alongside a Regex-scrubbed summary of its clinical working/function** (stripping out e-pharmacy ad spam) so users still understand what the medicine treats without risking an unsafe swap.
- **High-Accuracy, Task-Specific ML & DL Models (`backend/diagnostic_engine.py`):** Rather than relying on a single unconstrained LLM that can hallucinate diagnoses, every clinical screening task is routed to a dedicated, domain-trained model—**Random Forest** classifiers for Cardiology and Endocrinology (PCOS) and a transfer-learned **MobileNetV2 CNN** (`224×224`) for 7-class Dermatology lesion screening—paired with confidence/out-of-distribution (OOD) filtering to flag low-confidence or invalid uploads.
- **Strict OCR Grounding & Zero-Gibberish Policy (`src/ocr_engine.py`):** Agent 1 runs Gemini 2.5 Flash Vision at `temperature=0.0` with enforced JSON output, strictly permitting real Indian commercial brand hypotheses (`OR`-separated) and prohibiting phonetically fabricated drug names or guessed chemical salts from illegible handwriting.
- **Deterministic Clinical Safety Gate (`src/safety_gate.py` & `src/topsis_engine.py`):** Hard-coded guardrails run before any generic recommendation is displayed—blocking oral-to-liquid/injection dosage mismatches, enforcing exact `salt_composition` equivalence, verifying confidence and lexical thresholds (with direct brand override only on exact matches), and strictly filtering for lower-priced substitutes (`product_price < target_price`).
- **Deterministic Nutrition Math & Regex Validation (`backend/diet_planner.py`):** Caloric and metabolic targets (**BMR/TDEE**) are computed deterministically in Python rather than trusting LLM math, and structured meal plans from Groq Qwen are extracted and validated via Regex JSON parsing before rendering.
- **Crash-Safe Payloads & 5-Tier Fault Tolerance (`app.py` & `src/agents/tools.py`):** `app.py` recursively sanitizes Pandas `NaN` values into JSON-safe `null` values to prevent API or UI crashes on missing registry fields, while Agent 4 gracefully degrades down to a safe Tier-5 fallback (`confidence_score: 0.0`) if external APIs are unavailable.
- **Transparent Human-in-the-Loop Triage:** Every module operates strictly as an early-screening and decision-support layer—categorizing risk tiers and surfacing verified pharmacological information to support, never replace, licensed doctors and registered pharmacists.

---

## Clinical Disclaimer

MediGuide AI is built strictly as an academic early-screening, educational, and decision-support prototype. Diagnostic outputs, nutrition plans, and generic substitution suggestions must be reviewed and verified by a licensed medical practitioner or registered pharmacist prior to clinical use.
