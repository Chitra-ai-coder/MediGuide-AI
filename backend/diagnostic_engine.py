# backend/diagnostic_engine.py
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image

# Silence Scikit-Learn version mismatch warnings in terminal
warnings.filterwarnings("ignore", category=UserWarning)


class DiagnosticEngine:
    def __init__(self, models_dir=None):
        print("[+] Initializing Unified Diagnostic Engine...")
        if models_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.models_dir = os.path.join(base_dir, "models")
        else:
            self.models_dir = models_dir

        # 1. Model & Feature Paths
        self.heart_model_path = os.path.join(self.models_dir, "heart_disease_pipeline.pkl")
        self.heart_features_path = os.path.join(self.models_dir, "heart_disease_feature_names.joblib")
        self.pcos_model_path = os.path.join(self.models_dir, "pcos_detector_pipeline.pkl")
        self.pcos_features_path = os.path.join(self.models_dir, "pcos_feature_names.pkl")
        self.skin_model_path = os.path.join(self.models_dir, "skin_cancer_cnn_model_2.keras")

        # 2. Load Models & Feature Lists
        self.heart_pipeline = self._load_joblib(self.heart_model_path, "Heart Disease Pipeline")
        self.heart_features = self._load_joblib(self.heart_features_path, "Heart Disease Features")
        self.pcos_pipeline = self._load_joblib(self.pcos_model_path, "PCOS Detector Pipeline")
        self.pcos_features = self._load_joblib(self.pcos_features_path, "PCOS Features")
        self.skin_model = self._load_keras(self.skin_model_path, "Skin Cancer CNN (MobileNetV2)")

        # 3. Healthy Clinical Medians for PCOS Features
        self.pcos_defaults = {
            'Age (yrs)': 28.0,
            'Weight (Kg)': 58.0,
            'Height(Cm)': 158.0,
            'BMI': 23.2,
            'Blood Group': 15.0,
            'Pulse rate(bpm)': 72.0,
            'RR (breaths/min)': 18.0,
            'Hb(g/dl)': 11.8,
            'Cycle(R/I)': 2.0,
            'Cycle length(days)': 5.0,
            'Marraige Status (Yrs)': 4.0,
            'Pregnant(Y/N)': 0.0,
            'No. of aborptions': 0.0,
            'I   beta-HCG(mIU/mL)': 1.99,
            'II    beta-HCG(mIU/mL)': 1.99,
            'FSH(mIU/mL)': 5.2,
            'LH(mIU/mL)': 2.8,
            'FSH/LH': 1.85,
            'Hip(inch)': 38.0,
            'Waist(inch)': 32.0,
            'Waist:Hip Ratio': 0.84,
            'TSH (mIU/L)': 2.2,
            'AMH(ng/mL)': 3.2,
            'PRL(ng/mL)': 18.0,
            'Vit D3 (ng/mL)': 25.0,
            'PRG(ng/mL)': 0.3,
            'RBS(mg/dl)': 95.0,
            'Weight gain(Y/N)': 0.0,
            'hair growth(Y/N)': 0.0,
            'Skin darkening (Y/N)': 0.0,
            'Hair loss(Y/N)': 0.0,
            'Pimples(Y/N)': 0.0,
            'Fast food (Y/N)': 0.0,
            'Reg.Exercise(Y/N)': 0.0,
            'BP _Systolic (mmHg)': 115.0,
            'BP _Diastolic (mmHg)': 78.0,
            'Follicle No. (L)': 5.0,
            'Follicle No. (R)': 5.0,
            'Avg. F size (L) (mm)': 15.0,
            'Avg. F size (R) (mm)': 15.0,
            'Endometrium (mm)': 8.5
        }

        # 4. Skin Cancer Classes (HAM10000 7-class standard)
        self.skin_classes = [
            "Actinic keratoses (Precancerous)",      # 0: akiec
            "Basal cell carcinoma (Malignant)",      # 1: bcc
            "Benign keratosis (Benign)",             # 2: bkl
            "Dermatofibroma (Benign)",               # 3: df
            "Melanoma (Malignant)",                  # 4: mel
            "Melanocytic nevi (Benign)",             # 5: nv
            "Vascular lesions (Benign)"              # 6: vasc
        ]

        # Prior Calibration: Boost BCC detection while dampening Vascular class inflation
        self.ham10000_prior_correction = np.array([
            1.6,   # akiec
            5.0,   # bcc 
            1.1,   # bkl
            1.4,   # df
            1.5,   # mel
            0.55,  # nv
            0.5    # vasc 
        ], dtype=np.float32)

    def _load_joblib(self, path, name):
        if os.path.exists(path):
            print(f"    [✓] Loaded {name}")
            return joblib.load(path)
        print(f"    [!] Missing {name} at: {path}")
        return None

    def _load_keras(self, path, name):
        if os.path.exists(path):
            print(f"    [✓] Loaded {name}")
            return tf.keras.models.load_model(path)
        print(f"    [!] Missing {name} at: {path}")
        return None

    # =========================================================================
    # 1. HEART DISEASE PREDICTION
    # =========================================================================
    def predict_heart_disease(self, data: dict) -> dict:
        if self.heart_pipeline is None:
            return {"status": "error", "message": "Heart Disease model not loaded."}

        expected_cols = list(self.heart_features)
        row = {col: 0.0 for col in expected_cols}

        for k, v in data.items():
            if k in row and v is not None and v != "":
                row[k] = float(v)

        if "Sex" in data:
            row["Sex_M"] = 1.0 if str(data["Sex"]).upper() in ["M", "MALE", "1"] else 0.0

        if "ChestPainType" in data:
            cp = str(data["ChestPainType"]).upper()
            for t in ["ATA", "NAP", "TA"]:
                row[f"ChestPainType_{t}"] = 1.0 if cp == t else 0.0

        if "RestingECG" in data:
            ecg = str(data["RestingECG"])
            row["RestingECG_Normal"] = 1.0 if ecg == "Normal" else 0.0
            row["RestingECG_ST"] = 1.0 if ecg == "ST" else 0.0

        if "ExerciseAngina" in data:
            row["ExerciseAngina_Y"] = 1.0 if str(data["ExerciseAngina"]).upper() in ["Y", "YES", "1", "TRUE"] else 0.0

        if "ST_Slope" in data:
            slope = str(data["ST_Slope"])
            row["ST_Slope_Flat"] = 1.0 if slope == "Flat" else 0.0
            row["ST_Slope_Up"] = 1.0 if slope == "Up" else 0.0

        df_input = pd.DataFrame([row], columns=expected_cols)
        probs = self.heart_pipeline.predict_proba(df_input)[0]
        disease_prob = float(probs[1]) * 100.0

        if disease_prob >= 60.0:
            risk_tier = "HIGH RISK"
            rec = "Immediate cardiology consultation, ECG, and echocardiogram recommended."
        elif disease_prob >= 30.0:
            risk_tier = "MODERATE / BORDERLINE RISK"
            rec = "Clinical follow-up, lipid profile review, and stress testing advised."
        else:
            risk_tier = "LOW RISK"
            rec = "Routine cardiac vitals maintenance and healthy lifestyle."

        return {
            "status": "success",
            "condition": "Heart Disease",
            "risk_tier": risk_tier,
            "disease_probability_pct": round(disease_prob, 2),
            "normal_probability_pct": round(100.0 - disease_prob, 2),
            "recommendation": rec
        }

    # =========================================================================
    # 2. PCOS PREDICTION
    # =========================================================================
    def predict_pcos(self, data: dict) -> dict:
        if self.pcos_pipeline is None:
            return {"status": "error", "message": "PCOS model not loaded."}

        expected_cols = list(self.pcos_features)
        row = {col: self.pcos_defaults.get(col, 0.0) for col in expected_cols}

        for k, v in data.items():
            if k in row and v is not None and v != "":
                row[k] = float(v)

        if ("Weight (Kg)" in data or "Height(Cm)" in data) and "BMI" not in data:
            h_m = row["Height(Cm)"] / 100.0
            if h_m > 0:
                row["BMI"] = round(row["Weight (Kg)"] / (h_m ** 2), 2)

        if ("FSH(mIU/mL)" in data or "LH(mIU/mL)" in data) and "FSH/LH" not in data:
            if row["LH(mIU/mL)"] > 0:
                row["FSH/LH"] = round(row["FSH(mIU/mL)"] / row["LH(mIU/mL)"], 2)

        if ("Waist(inch)" in data or "Hip(inch)" in data) and "Waist:Hip Ratio" not in data:
            if row["Hip(inch)"] > 0:
                row["Waist:Hip Ratio"] = round(row["Waist(inch)"] / row["Hip(inch)"], 2)

        df_input = pd.DataFrame([row], columns=expected_cols)
        probs = self.pcos_pipeline.predict_proba(df_input)[0]
        pcos_prob = float(probs[1]) * 100.0

        if pcos_prob >= 60.0:
            risk_tier = "HIGH RISK (Positive Indicators)"
            rec = "Gynecological and endocrine evaluation (pelvic ultrasound & hormonal panel) recommended."
        elif pcos_prob >= 35.0:
            risk_tier = "MODERATE / BORDERLINE RISK"
            rec = "Monitor menstrual regularity and consider follow-up hormone screening."
        else:
            risk_tier = "LOW RISK"
            rec = "Low probability of PCOS based on provided clinical markers."

        return {
            "status": "success",
            "condition": "Polycystic Ovary Syndrome (PCOS)",
            "risk_tier": risk_tier,
            "pcos_probability_pct": round(pcos_prob, 2),
            "normal_probability_pct": round(100.0 - pcos_prob, 2),
            "computed_bmi": row["BMI"],
            "recommendation": rec
        }

    # =========================================================================
    # 3. SKIN CANCER PREDICTION + BULLETPROOF OOD GATEKEEPER
    # =========================================================================
    def _validate_dermatoscopic_image(self, img_array: np.ndarray) -> tuple:
        """
        OOD Gatekeeper: Biological color thresholds, maximum darkness limits, 
        and extreme pixel-contrast structural lines.
        """
        r, g, b = img_array[:, :, 0], img_array[:, :, 1], img_array[:, :, 2]
        
        # 1. Biological Skin Tone Check (Melanin/Hemoglobin Rule)
        skin_mask = (r > (g + 2)) & (g > (b - 10)) & (r > 40)
        skin_ratio = float(np.mean(skin_mask))
        
        # 2. Dark Vignette Check (Microscope borders)
        dark_mask = (r < 50) & (g < 50) & (b < 50)
        dark_ratio = float(np.mean(dark_mask))
        
        # NEW RULE: A true medical image can have dark corners, but it cannot be a mostly dark room.
        if dark_ratio > 0.45:
            return False, "Image is heavily shadowed or too dark. Please upload a well-lit dermatoscopic photo."
            
        # NEW RULE: The image must contain a minimum baseline of actual illuminated skin.
        if skin_ratio < 0.25:
            return False, "Not enough biological skin detected. Please ensure the lesion is well-lit and centered."
        
        # 3. Combine masks to calculate total valid clinical area
        valid_clinical_mask = skin_mask | dark_mask
        clinical_ratio = float(np.mean(valid_clinical_mask))
        
        # Reject backgrounds (e.g., white walls, bright rooms, blue skies)
        if clinical_ratio < 0.65:
            return False, "Image contains non-biological backgrounds. Please upload a pure macro skin lesion."

        # 4. Structural Artificial Edge Check (Blocks Iron Man, Faces, Objects)
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        gx = np.abs(np.diff(gray, axis=1))
        gy = np.abs(np.diff(gray, axis=0))
        
        extreme_edges_x = float(np.mean(gx > 45))
        extreme_edges_y = float(np.mean(gy > 45))
        
        # If more than 1.5% of the image is made of extreme structural edges, it's not a macro lesion.
        if extreme_edges_x > 0.015 or extreme_edges_y > 0.015:
            return False, "High-contrast structural edges detected (faces, glasses, or objects). The AI strictly requires a soft macro dermatoscopic photo."

        return True, "Valid dermatoscopic candidate"

    def predict_skin_lesion(self, image_path: str, melanoma_threshold: float = 0.20) -> dict:
        if self.skin_model is None:
            return {"status": "error", "message": "Skin Cancer model not loaded."}
        if not os.path.exists(image_path):
            return {"status": "error", "message": f"Image not found at {image_path}"}

        raw_img = Image.open(image_path).convert("RGB")
        img_resized = raw_img.resize((224, 224))
        img_array = np.array(img_resized, dtype=np.float32)

        # 1. Gatekeeper Check 
        is_valid, validation_msg = self._validate_dermatoscopic_image(img_array)
        if not is_valid:
            return {
                "status": "invalid_image",
                "condition": "Out-of-Distribution Image Rejected",
                "risk_tier": "INVALID INPUT: Not a Close-Up Skin Lesion",
                "primary_prediction": "Rejected by Dermatoscopic Gatekeeper",
                "top_confidence_pct": 0.0,
                "melanoma_risk_pct": 0.0,
                "recommendation": validation_msg,
                "class_probabilities": {}
            }

        # 2. Evaluate Image
        tensor_0_1 = np.expand_dims(img_array / 255.0, axis=0)
        tensor_mobilenet = preprocess_input(np.expand_dims(img_array.copy(), axis=0))

        preds_0_1 = self.skin_model.predict(tensor_0_1, verbose=0)[0]
        preds_mobilenet = self.skin_model.predict(tensor_mobilenet, verbose=0)[0]
        raw_preds = preds_0_1 if np.max(preds_0_1) >= np.max(preds_mobilenet) else preds_mobilenet

        # 3. Class-weight calibration
        calibrated_scores = raw_preds * self.ham10000_prior_correction
        calibrated_preds = calibrated_scores / np.sum(calibrated_scores)

        top_idx = int(np.argmax(calibrated_preds))
        top_class = self.skin_classes[top_idx]
        top_conf = float(calibrated_preds[top_idx]) * 100.0

        melanoma_conf = float(calibrated_preds[4]) * 100.0
        bcc_conf = float(calibrated_preds[1]) * 100.0
        akiec_conf = float(calibrated_preds[0]) * 100.0
        total_malignancy_risk = melanoma_conf + bcc_conf + akiec_conf

        # 4. Decoupled Clinical Risk Logic
        if (top_idx == 4) or (melanoma_conf >= (melanoma_threshold * 100.0) and top_idx in [4, 5]):
            risk_tier = "HIGH RISK WARNING: Elevated Melanoma Probability"
            if top_idx == 5:
                top_class = f"Suspected Melanoma / Atypical Nevus ({melanoma_conf:.1f}% Melanoma Risk)"
            rec = "Immediate dermatoscopic examination and excisional biopsy evaluation advised."

        elif (top_idx in [0, 1]) or (bcc_conf >= 18.0):
            risk_tier = "HIGH RISK: Malignant / Carcinoma Indicators"
            if top_idx not in [0, 1]:
                top_class = f"Suspected Basal Cell Carcinoma ({bcc_conf:.1f}% BCC Risk)"
            rec = "Clinical evaluation for non-melanoma skin cancer (BCC/SCC) recommended."

        elif total_malignancy_risk >= 20.0 or "Malignant" in top_class or "Precancerous" in top_class:
            risk_tier = "HIGH / MODERATE RISK: Suspicious Lesion Features"
            rec = "Dermatologist consultation and dermatoscopic monitoring advised."

        else:
            risk_tier = "LOW RISK: Likely Benign Lesion"
            rec = "Routine skin self-examination; observe for ABCDE changes."

        all_probs = {
            self.skin_classes[i]: round(float(calibrated_preds[i]) * 100.0, 2)
            for i in range(len(self.skin_classes))
        }

        return {
            "status": "success",
            "condition": "Skin Lesion Classification",
            "primary_prediction": top_class,
            "top_confidence_pct": round(top_conf, 2),
            "melanoma_risk_pct": round(melanoma_conf, 2),
            "total_malignancy_risk_pct": round(total_malignancy_risk, 2),
            "risk_tier": risk_tier,
            "recommendation": rec,
            "class_probabilities": all_probs
        }