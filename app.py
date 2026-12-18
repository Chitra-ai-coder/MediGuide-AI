# app.py
import os
import shutil
import math
from fastapi import FastAPI, UploadFile, File, Body, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# Import our custom backend modules
from backend.diagnostic_engine import DiagnosticEngine
from src.agents.main_chat import run_multi_agent_workflow
from backend.diet_planner import DietPlannerEngine

# 1. Initialize FastAPI Application
app = FastAPI(title="MediGuide AI Backend", version="1.0")

# Enable CORS so your frontend (HTML/JS) can securely talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Resolve project root directory for reliable file paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")

# Ensure all required directories exist
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

# Mount static directory for CSS/JS files
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Set up template rendering
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# 2. Load the Diagnostic Engine (Loads Models ONCE when server starts)
engine = DiagnosticEngine()
# 3. Load the Diet Planner Engine (Loads Groq API Key)
diet_engine = DietPlannerEngine()

# =========================================================================
# HELPER FUNCTIONS
# =========================================================================
def sanitize_for_json(data):
    """Recursively removes NaN values from dictionaries/lists so FastAPI doesn't crash."""
    if isinstance(data, dict):
        return {k: sanitize_for_json(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [sanitize_for_json(v) for v in data]
    elif isinstance(data, float) and math.isnan(data):
        return None  # Converts NaN to a JSON-safe 'null'
    return data

# =========================================================================
# ROUTES / ENDPOINTS
# =========================================================================

@app.get("/")
def serve_frontend(request: Request):
    """ Serves the testing frontend UI at http://localhost:8000 """
    index_path = os.path.join(TEMPLATES_DIR, "index.html")
    if os.path.exists(index_path):
        # Explicitly name the arguments to support the latest FastAPI version
        return templates.TemplateResponse(
            request=request, 
            name="index.html", 
            context={"request": request}
        )
    return {"message": "MediGuide API is running! Place index.html inside templates/ to view the UI."}

@app.get("/api/health")
def health_check():
    """ Quick status check for loaded models """
    return {
        "status": "online",
        "models_loaded": {
            "heart_disease": engine.heart_pipeline is not None,
            "pcos_detector": engine.pcos_pipeline is not None,
            "skin_cancer_cnn": engine.skin_model is not None,
        }
    }

@app.post("/api/predict/heart")
def predict_heart_api(data: dict = Body(...)):
    """ Endpoint for Heart Disease Prediction (Accepts JSON from frontend) """
    result = engine.predict_heart_disease(data)
    return result

@app.post("/api/predict/pcos")
def predict_pcos_api(data: dict = Body(...)):
    """ Endpoint for PCOS Prediction (Accepts JSON from frontend) """
    result = engine.predict_pcos(data)
    return result

@app.post("/api/predict/skin")
async def predict_skin_api(file: UploadFile = File(...)):
    """ Endpoint for Skin Cancer Lesion upload """
    file_path = os.path.join(UPLOAD_DIR, f"skin_{file.filename}")
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        result = engine.predict_skin_lesion(file_path)
        return result
    finally:
        # Clean up the image even if an error occurs
        if os.path.exists(file_path):
            os.remove(file_path)

@app.post("/api/diet/generate")
async def generate_diet(request: Request):
    data = await request.json()
    result = diet_engine.generate_meal_plan(data)
    return result

@app.post("/api/prescription/analyze")
async def analyze_prescription_api(file: UploadFile = File(...)):
    """ Endpoint for Multi-Agent Prescription Analysis """
    file_path = os.path.join(UPLOAD_DIR, f"presc_{file.filename}")
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Run the multi-agent workflow
        raw_result = run_multi_agent_workflow(file_path)
        
        # Scrub out any Pandas NaNs from the medicine dataset before returning
        safe_result = sanitize_for_json(raw_result)
        
        return safe_result
    finally:
        # Clean up the image even if an error occurs
        if os.path.exists(file_path):
            os.remove(file_path)

# =========================================================================
# START SERVER
# =========================================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)