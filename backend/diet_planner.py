# backend/diet_planner.py
import os
import json
from groq import Groq

class DietPlannerEngine:
    def __init__(self):
        print("[+] Initializing Hybrid Diet Planner Engine...")
        self.groq_api_key = os.environ.get("GROQ_API_KEY")
        if not self.groq_api_key:
            print("    [!] WARNING: GROQ_API_KEY not found in environment variables.")
        else:
            self.client = Groq(api_key=self.groq_api_key)

    def calculate_macros(self, age: int, weight_kg: float, height_cm: float, sex: str, activity_level: str, goal: str) -> dict:
        """
        Calculates Basal Metabolic Rate (BMR) and Total Daily Energy Expenditure (TDEE).
        Uses the Mifflin-St Jeor Equation.
        """
        # 1. Calculate BMR
        if sex.upper() in ['M', 'MALE']:
            bmr = (10 * weight_kg) + (6.25 * height_cm) - (5 * age) + 5
        else:
            bmr = (10 * weight_kg) + (6.25 * height_cm) - (5 * age) - 161

        # 2. Activity Multipliers
        activity_multipliers = {
            "sedentary": 1.2,        # Little or no exercise
            "light": 1.375,          # Light exercise 1-3 days/week
            "moderate": 1.55,        # Moderate exercise 3-5 days/week
            "active": 1.725,         # Heavy exercise 6-7 days/week
            "very_active": 1.9       # Very heavy exercise/physical job
        }
        multiplier = activity_multipliers.get(activity_level.lower(), 1.2)
        tdee = bmr * multiplier

        # 3. Goal Adjustments
        if goal.lower() == "weight_loss":
            target_calories = tdee - 500
        elif goal.lower() == "weight_gain":
            target_calories = tdee + 500
        else:
            target_calories = tdee # Maintenance

        # Safety baseline: Never recommend dropping below 1200 kcal
        target_calories = max(target_calories, 1200)

        # 4. Macronutrient Split (Standard: 30% Protein, 40% Carbs, 30% Fat)
        protein_cals = target_calories * 0.30
        carbs_cals = target_calories * 0.40
        fat_cals = target_calories * 0.30

        # Grams (Protein/Carbs = 4 kcal/g, Fat = 9 kcal/g)
        return {
            "bmr": round(bmr),
            "tdee": round(tdee),
            "target_calories": round(target_calories),
            "protein_g": round(protein_cals / 4),
            "carbs_g": round(carbs_cals / 4),
            "fat_g": round(fat_cals / 9)
        }

    def generate_meal_plan(self, user_data: dict) -> dict:
        """
        Generates a structured meal plan using Groq LLM bounded by mathematical targets.
        """
        if not self.client:
            return {"status": "error", "message": "Groq client not initialized. Check API key."}

        # Safely extract and convert numeric inputs, falling back to defaults if empty
        raw_age = user_data.get("age")
        raw_weight = user_data.get("weight")
        raw_height = user_data.get("height")
        
        safe_age = int(raw_age) if raw_age else 30
        safe_weight = float(raw_weight) if raw_weight else 70.0
        safe_height = float(raw_height) if raw_height else 170.0

        # 1. Run the Math
        macros = self.calculate_macros(
            age=safe_age,
            weight_kg=safe_weight,
            height_cm=safe_height,
            sex=user_data.get("sex", "M"),
            activity_level=user_data.get("activity_level", "sedentary"),
            goal=user_data.get("goal", "maintenance")
        )

        diet_preference = user_data.get("diet_preference", "Strict Vegetarian")
        region = user_data.get("region", "Indian")

        # 2. Construct LLM Prompt
        # 2. Construct LLM Prompt
        # 2. Construct LLM Prompt
        system_prompt = f"""
                    You are an expert clinical nutritionist generating a personalized 1-day meal plan.
                    CRITICAL RULES:
                    1. The user's diet preference is strictly: {diet_preference}. Do not include any violating ingredients.
                    2. The cuisine style should be primarily {region}.
                    3. The total nutritional value of the day MUST closely match these targets:
                    - Calories: {macros['target_calories']} kcal
                    - Protein: {macros['protein_g']}g
                    - Carbohydrates: {macros['carbs_g']}g
                    - Fat: {macros['fat_g']}g
                    4. For EACH meal segment (Breakfast, Lunch, Snack, Dinner), you MUST provide exactly 2 different meal options. Keep item descriptions concise.

                    Output exactly in this JSON structure and nothing else:
                    {{
                        "summary": "Brief motivational summary",
                        "total_nutrition": {{"calories": 0, "protein": 0, "carbs": 0, "fat": 0}},
                        "meals": [
                            {{
                                "meal_name": "Breakfast", 
                                "options": [
                                    {{"title": "Option 1: Paneer Scramble", "items": ["Item A", "Item B"], "calories": 0, "protein": 0}},
                                    {{"title": "Option 2: Oats Porridge", "items": ["Item A", "Item B"], "calories": 0, "protein": 0}}
                                ]
                            }},
                            {{
                                "meal_name": "Lunch", 
                                "options": [
                                    {{"title": "Option 1: ...", "items": ["...", "..."], "calories": 0, "protein": 0}},
                                    {{"title": "Option 2: ...", "items": ["...", "..."], "calories": 0, "protein": 0}}
                                ]
                            }},
                            {{
                                "meal_name": "Snack", 
                                "options": [
                                    {{"title": "Option 1: ...", "items": ["...", "..."], "calories": 0, "protein": 0}},
                                    {{"title": "Option 2: ...", "items": ["...", "..."], "calories": 0, "protein": 0}}
                                ]
                            }},
                            {{
                                "meal_name": "Dinner", 
                                "options": [
                                    {{"title": "Option 1: ...", "items": ["...", "..."], "calories": 0, "protein": 0}},
                                    {{"title": "Option 2: ...", "items": ["...", "..."], "calories": 0, "protein": 0}}
                                ]
                            }}
                        ]
                    }}
                    """

        try:
            # 3. Execute Groq API Call
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user", 
                        "content": "Generate my meal plan based on the strict JSON format. IMPORTANT: Randomize the dish selection completely. Give me unique, diverse, and completely new recipe ideas this time."
                    }
                ],
                model="qwen/qwen3.8-27b",
                response_format={"type": "json_object"},
                temperature=0.85, # Increased from 0.3 for maximum variety
                max_tokens=950
            )

            response_content = chat_completion.choices[0].message.content
            meal_plan = json.loads(response_content)
            
            return {
                "status": "success",
                "clinical_math": macros,
                "meal_plan": meal_plan
            }
            
        except Exception as e:
            return {"status": "error", "message": f"Groq API or parsing failed: {str(e)}"}