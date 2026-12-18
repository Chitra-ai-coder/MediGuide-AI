# src/ocr_engine.py
import os
from google import genai
from google.genai import types
from dotenv import load_dotenv
from PIL import Image

class OCREngine:
    def __init__(self):
        # Load the GEMINI_API_KEY from your .env file
        load_dotenv()
        
        # Initialize the modern Gemini Client
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in .env file!")
            
        self.client = genai.Client(api_key=api_key)
        self.vision_model = "gemini-2.5-flash"

    def extract_text_from_image(self, image_path):
        """
        Passes the local image directly to Gemini to extract the raw unstructured text 
        and forces a clean JSON output.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found at {image_path}")

        try:
            # Open the image using Pillow (PIL)
            img = Image.open(image_path)
            
            # --- SPEED OPTIMIZATION: In-Memory Compression ---
            # Shrink the image payload to a max of 1024x1024 while maintaining aspect ratio.
            # This drastically reduces network upload time and Gemini vision processing latency.
            img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            
            prompt = """
        You are a Senior Clinical Pharmacist in India with 20 years of experience. Your job is to transcribe this highly illegible prescription.
        
        CRITICAL RULES FOR CLINICAL REASONING:
        1. BRAND NAMES ONLY: You must ONLY output the exact commercial Brand Names based on the visual strokes (e.g., 'Laveta-A', 'Karvol Plus'). NEVER output underlying chemical salt compositions (e.g., NEVER write 'Levocetirizine + Montelukast'). If you cannot read it, do not guess the chemical.
        2. NO GIBBERISH: NEVER output fake, phonetically guessed words. Every guess MUST be a real pharmaceutical brand sold in India.
        3. CLINICAL SYNERGY: Use disease context (e.g., ENT, Allergies) to solve messy words.
        4. MULTIPLE HYPOTHESES: Provide up to 3 REAL drug brand name guesses, separated by ' OR '.
        5. ISOLATE DATA: Keep the strength and form in their own keys.
        
        Return STRICTLY a JSON object with a single key "medicines" containing a list of dictionaries.
        Example Format:
        {
          "medicines": [
            {
              "brand_name_hypotheses": "Laveta-A OR Levocet-A OR L-Montus",
              "strength": "",
              "form": "Capsule",
              "instructions": "TDS x 2 months"
            }
          ]
        }
        """
            # Generate content and enforce JSON output
            response = self.client.models.generate_content(
                model=self.vision_model,
                contents=[img, prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0
                )
            )
            
            return response.text

        except Exception as e:
            print(f"[!] OCR Engine Error: {e}")
            return None

if __name__ == "__main__":
    # Test script to verify the Vision API works
    engine = OCREngine()
    
    # Target your saved image
    test_image_path = "data/test_images/sample_prescription.jpg" 
    
    print("[+] Sending compressed image to modern Gemini Vision...")
    extracted_json = engine.extract_text_from_image(test_image_path)
    
    print("\n[+] Final OCR JSON Output:")
    print("-------------------")
    print(extracted_json)
    print("-------------------")