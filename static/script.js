// =========================================================================
// ROUTING, VIEW NAVIGATION & BACKGROUND SWAPPING
// =========================================================================

function switchView(viewId, bgState) {
    if (bgState) {
        document.body.setAttribute('data-active-bg', bgState);
    }

    document.querySelectorAll('.view-container').forEach(el => {
        el.classList.remove('active');
        el.classList.add('hidden'); 
    });
    
    const target = document.getElementById(viewId);
    if (target) {
        target.classList.remove('hidden');
        void target.offsetWidth; 
        target.classList.add('active');
    }

    document.querySelectorAll('.nav-pill').forEach(pill => {
        pill.classList.remove('active-nav');
    });
    
    if (viewId === 'view-home') {
        const homePills = document.querySelectorAll('.nav-center div:nth-child(1)');
        homePills.forEach(p => p.classList.add('active-nav'));
    } else if (viewId === 'view-about') {
        const aboutPills = document.querySelectorAll('.nav-center div:nth-child(2)');
        aboutPills.forEach(p => p.classList.add('active-nav'));
    }
}

function openModule(moduleId, bgState) {
    const allTabs = document.querySelectorAll('.tab-content');
    allTabs.forEach(tab => {
        tab.classList.remove('active');
        tab.style.display = 'none';
    });
    
    const activeTab = document.getElementById(moduleId);
    if (activeTab) {
        activeTab.classList.add('active');
        activeTab.style.display = 'block';
    }
    
    switchView('view-dashboard', bgState);
    
    document.getElementById('result-card').classList.add('hidden');
    document.getElementById('empty-state').classList.remove('hidden');
    
    const badge = document.getElementById('status-badge');
    badge.textContent = "Awaiting Input";
    badge.className = "badge";
}

// =========================================================================
// FILE UPLOAD & PREVIEW HANDLERS
// =========================================================================

function previewSkinImage(event) {
    const reader = new FileReader();
    const imagePreview = document.getElementById('skin-image-preview');
    const placeholder = document.getElementById('skin-upload-placeholder');
    
    reader.onload = function() {
        imagePreview.src = reader.result;
        imagePreview.classList.remove('hidden');
        placeholder.classList.add('hidden');
    };
    if (event.target.files && event.target.files[0]) {
        reader.readAsDataURL(event.target.files[0]);
    }
}

function previewRxImage(event) {
    const reader = new FileReader();
    const imagePreview = document.getElementById('rx-image-preview');
    const placeholder = document.getElementById('rx-upload-placeholder');
    
    reader.onload = function() {
        imagePreview.src = reader.result;
        imagePreview.classList.remove('hidden');
        placeholder.classList.add('hidden');
    };
    if (event.target.files && event.target.files[0]) {
        reader.readAsDataURL(event.target.files[0]);
    }
}

// =========================================================================
// CHART.JS DONUT RENDERING ENGINE
// =========================================================================

let resultChart = null;

function renderChart(data) {
    const canvas = document.getElementById('resultChart');
    const ctx = canvas.getContext('2d');
    
    if (resultChart) resultChart.destroy();

    let labels = [];
    let chartData = [];
    let bgColors = [];
    let centerPercent = "0%";
    let centerLabel = "Risk";

    if (data.class_probabilities) {
        labels = Object.keys(data.class_probabilities);
        chartData = Object.values(data.class_probabilities);
        bgColors = ['#f87171', '#ef4444', '#86efac', '#34d399', '#991b1b', '#93c5fd', '#fcd34d'];
        centerPercent = Math.round(data.total_malignancy_risk_pct || 0) + "%";
        centerLabel = "Malignancy";
    } else if (data.disease_probability_pct !== undefined) {
        labels = ['Cardiac Risk', 'Normal / Negative'];
        chartData = [data.disease_probability_pct, data.normal_probability_pct];
        bgColors = ['#ef4444', '#cbd5e1'];
        centerPercent = Math.round(data.disease_probability_pct) + "%";
        centerLabel = "Cardiac Risk";
    } else if (data.pcos_probability_pct !== undefined) {
        labels = ['PCOS Risk', 'Normal / Negative'];
        chartData = [data.pcos_probability_pct, data.normal_probability_pct];
        bgColors = ['#f59e0b', '#cbd5e1'];
        centerPercent = Math.round(data.pcos_probability_pct) + "%";
        centerLabel = "PCOS Risk";
    } else {
        return;
    }

    document.getElementById('chart-center-val').textContent = centerPercent;
    document.getElementById('chart-center-label').textContent = centerLabel;

    resultChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: chartData,
                backgroundColor: bgColors,
                borderWidth: 0,
                hoverOffset: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '76%',
            plugins: {
                legend: { display: false },
                tooltip: {
                    enabled: true,
                    backgroundColor: 'rgba(255, 255, 255, 0.95)',
                    titleColor: '#0f172a',
                    bodyColor: '#334155',
                    borderColor: '#e2e8f0',
                    borderWidth: 1,
                    padding: 10,
                    callbacks: {
                        label: function(context) { return ` ${context.label}: ${context.raw}%`; }
                    }
                }
            }
        }
    });
}

// =========================================================================
// CLINICAL REPORT PRESENTATION
// =========================================================================

function displayResult(data) {
    const card = document.getElementById('result-card');
    const emptyState = document.getElementById('empty-state');
    const badge = document.getElementById('status-badge');
    const chartWrapper = document.querySelector('.chart-wrapper');
    const recBoxTitle = document.getElementById('rec-box-title');
    const recBox = document.getElementById('result-rec');

    emptyState.classList.add('hidden');
    card.classList.remove('hidden', 'risk-high', 'risk-mod', 'risk-low');
    
    badge.textContent = "Analysis Complete";
    badge.className = "badge completed";

    document.getElementById('result-condition').textContent = data.condition || "Diagnostic Evaluation";
    document.getElementById('result-tier').textContent = data.risk_tier || data.status;

    if (data.status === "error" || data.status === "invalid_image") {
        card.classList.add('risk-high');
        badge.textContent = "Evaluation Rejected";
        badge.className = "badge";
        document.getElementById('result-class').textContent = data.primary_prediction || "OOD Rejection";
        recBoxTitle.textContent = "System Advisory";
        recBox.textContent = data.message || data.recommendation;
        chartWrapper.classList.add('hidden');
        return;
    }

    const tier = (data.risk_tier || "").toLowerCase();
    if (tier.includes('high')) card.classList.add('risk-high');
    else if (tier.includes('moderate') || tier.includes('borderline')) card.classList.add('risk-mod');
    else card.classList.add('risk-low');

    const classification = data.primary_prediction || (tier.includes('high') ? "Positive Indicator" : "Normal / Negative");
    document.getElementById('result-class').textContent = classification;
    
    recBoxTitle.textContent = "Clinical Recommendation";
    recBox.textContent = data.recommendation || "";

    chartWrapper.classList.remove('hidden');
    renderChart(data);
}

// =========================================================================
// API INVOCATIONS
// =========================================================================

async function analyzeSkinLesion() {
    const fileInput = document.getElementById('skin-image');
    if (!fileInput.files.length) return alert("Please upload a dermatoscopic image first.");
    
    const badge = document.getElementById('status-badge');
    badge.textContent = "Running MobileNetV2...";
    badge.className = "badge";
    
    const formData = new FormData();
    formData.append('file', fileInput.files[0]);

    try {
        const response = await fetch('/api/predict/skin', { method: 'POST', body: formData });
        const data = await response.json();
        displayResult(data);
    } catch (e) {
        alert("Server connection failed.");
    }
}

async function analyzeHeart() {
    const badge = document.getElementById('status-badge');
    badge.textContent = "Evaluating Hemodynamics...";
    badge.className = "badge";

    const payload = {
        "Age": document.getElementById('h-age').value,
        "Sex": document.getElementById('h-sex').value,
        "ChestPainType": document.getElementById('h-cpt').value,
        "RestingBP": document.getElementById('h-bp').value,
        "Cholesterol": document.getElementById('h-chol').value,
        "FastingBS": document.getElementById('h-fbs').value,
        "RestingECG": document.getElementById('h-ecg').value,
        "MaxHR": document.getElementById('h-hr').value,
        "ExerciseAngina": document.getElementById('h-angina').value,
        "Oldpeak": document.getElementById('h-oldpeak').value,
        "ST_Slope": document.getElementById('h-slope').value
    };

    try {
        const response = await fetch('/api/predict/heart', {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload)
        });
        const data = await response.json();
        displayResult(data);
    } catch (e) { alert("Server connection failed."); }
}

async function analyzePCOS() {
    const badge = document.getElementById('status-badge');
    badge.textContent = "Evaluating Endocrine Markers...";
    badge.className = "badge";

    // Updated with the new clinical fields (Cycle Length, TSH, Beta-HCG, etc.)
    const payload = {
        "Age (yrs)": document.getElementById('p-age').value,
        "Weight (Kg)": document.getElementById('p-weight').value,
        "Height(Cm)": document.getElementById('p-height').value,
        "Cycle(R/I)": document.getElementById('p-cycle').value,
        "Cycle length(days)": document.getElementById('p-cycle-length').value,
        "Weight gain(Y/N)": document.getElementById('p-gain').value,
        "Skin darkening (Y/N)": document.getElementById('p-darkening').value,
        "hair growth(Y/N)": document.getElementById('p-hair').value,
        "Pimples(Y/N)": document.getElementById('p-pimples').value,
        "FSH(mIU/mL)": document.getElementById('p-fsh').value,
        "LH(mIU/mL)": document.getElementById('p-lh').value,
        "I   beta-HCG(mIU/mL)": document.getElementById('p-bhcg-1').value,
        "II    beta-HCG(mIU/mL)": document.getElementById('p-bhcg-2').value,
        "TSH (mIU/L)": document.getElementById('p-tsh').value,
        "Follicle No. (L)": document.getElementById('p-foll-l').value,
        "Follicle No. (R)": document.getElementById('p-foll-r').value,
        "Avg. F size (L) (mm)": document.getElementById('p-foll-size-l').value,
        "Avg. F size (R) (mm)": document.getElementById('p-foll-size-r').value,
        "Fast food (Y/N)": document.getElementById('p-fast-food').value,
        "Reg.Exercise(Y/N)": document.getElementById('p-exercise').value,
        "RBS(mg/dl)": document.getElementById('p-rbs').value
    };

    try {
        const response = await fetch('/api/predict/pcos', {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload)
        });
        const data = await response.json();
        displayResult(data);
    } catch (e) { alert("Server connection failed."); }
}

async function analyzeRx() {
    const fileInput = document.getElementById('rx-image');
    if (!fileInput.files.length) return alert("Please upload a prescription document first.");

    const badge = document.getElementById('status-badge');
    badge.textContent = "Multi-Agent OCR Extraction...";
    badge.className = "badge";

    const formData = new FormData();
    formData.append('file', fileInput.files[0]);

    try {
        const response = await fetch('/api/prescription/analyze', { method: 'POST', body: formData });
        const data = await response.json();

        const card = document.getElementById('result-card');
        const emptyState = document.getElementById('empty-state');
        
        emptyState.classList.add('hidden');
        card.classList.remove('hidden', 'risk-high', 'risk-mod', 'risk-low');
        card.classList.add('risk-low');
        
        badge.textContent = "Analysis Complete";
        badge.className = "badge completed";
        
        document.getElementById('result-condition').textContent = "Prescription OCR Analysis";
        document.getElementById('result-tier').textContent = `${data.medications_found || 0} Medications Detected`;
        document.getElementById('result-class').textContent = "Multi-Agent Verification & Pricing";
        
        const chartWrapper = document.querySelector('.chart-wrapper');
        if (chartWrapper) chartWrapper.classList.add('hidden');

        document.getElementById('rec-box-title').textContent = "Identified Medications & Alternatives";
        const recBox = document.getElementById('result-rec');
        
        if (!data.results || data.results.length === 0) {
            recBox.innerHTML = `<p class="text-muted">No specific pharmaceutical matches found.</p>`;
            return;
        }

        let html = `<div class="rx-results-list">`;
        data.results.forEach((item, index) => {
            const orig = item.original || {};
            const name = orig.matched_product_name || orig.extracted_query_name || orig.query_raw || "Unknown Medicine";
            const salt = orig.salt_composition && orig.salt_composition !== "Verified Standard Formulation" ? orig.salt_composition : "Standard Formulation";
            const price = orig.product_price || orig.price || "Price N/A";
            const mfg = orig.manufacturer ? `Mfg: ${orig.manufacturer}` : "";

            html += `
                <div class="rx-med-card">
                    <div class="rx-med-header">
                        <span class="rx-med-index">#${index + 1}</span>
                        <div class="rx-med-info">
                            <h4 class="rx-med-name">${name}</h4>
                            ${mfg ? `<span class="rx-med-mfg">${mfg}</span>` : ""}
                        </div>
                        <span class="rx-med-price">${price}</span>
                    </div>
                    <p class="rx-med-salt">${salt}</p>
            `;

            if (item.alternatives && item.alternatives.length > 0) {
                html += `
                    <div class="rx-alt-section">
                        <span class="rx-alt-title">Cost-Saving Alternatives:</span>
                        <div class="rx-alt-grid">
                `;
                item.alternatives.forEach(alt => {
                    html += `
                        <div class="rx-alt-chip">
                            <strong>${alt.product_name}</strong>
                            <span>₹${alt.price} · ${alt.manufacturer || "Generic"}</span>
                        </div>
                    `;
                });
                html += `</div></div>`;
            }
            html += `</div>`;
        });

        html += `</div>`;
        recBox.innerHTML = html;
    } catch (e) { 
        alert("Server connection failed."); 
        badge.textContent = "Awaiting Input";
    }
}

// NEW: Diet Generator Function
async function generateDiet() {
    const badge = document.getElementById('status-badge');

    // NEW: Validation Check to ensure inputs are not empty strings before processing
    if (!document.getElementById('d-age').value || !document.getElementById('d-weight').value || !document.getElementById('d-height').value) {
        alert("Please fill in your Age, Weight, and Height to generate a meal plan.");
        badge.textContent = "Awaiting Input";
        badge.className = "badge";
        return;
    }

    badge.textContent = "Generating Metabolic Meal Plan...";
    badge.className = "badge";

    const payload = {
        "age": document.getElementById('d-age').value,
        "weight": document.getElementById('d-weight').value,
        "height": document.getElementById('d-height').value,
        "sex": document.getElementById('d-sex').value,
        "activity_level": document.getElementById('d-activity').value,
        "goal": document.getElementById('d-goal').value,
        "diet_preference": document.getElementById('d-preference').value,
        "region": document.getElementById('d-region').value
    };

    try {
        const response = await fetch('/api/diet/generate', {
            method: 'POST', 
            headers: { 'Content-Type': 'application/json' }, 
            body: JSON.stringify(payload)
        });
        
        const data = await response.json();
        
        const card = document.getElementById('result-card');
        const emptyState = document.getElementById('empty-state');
        const chartWrapper = document.querySelector('.chart-wrapper');
        const recBoxTitle = document.getElementById('rec-box-title');
        const recBox = document.getElementById('result-rec');
        
        emptyState.classList.add('hidden');
        card.classList.remove('hidden', 'risk-high', 'risk-mod');
        card.classList.add('risk-low');
        
        if (chartWrapper) chartWrapper.classList.add('hidden');

        if (data.status === "error") {
            badge.textContent = "Generation Failed";
            badge.className = "badge";
            document.getElementById('result-condition').textContent = "Nutrition Engine Error";
            document.getElementById('result-tier').textContent = "API Error";
            document.getElementById('result-class').textContent = "Groq Connection Failed";
            recBoxTitle.textContent = "System Advisory";
            recBox.textContent = data.message;
            return;
        }
        
        badge.textContent = "Plan Generated";
        badge.className = "badge completed";
        
        document.getElementById('result-condition').textContent = "Personalized Nutrition Plan";
        document.getElementById('result-tier').textContent = `${data.clinical_math.target_calories} kcal/day`;
        document.getElementById('result-class').textContent = `Macro Split: ${data.clinical_math.protein_g}g P | ${data.clinical_math.carbs_g}g C | ${data.clinical_math.fat_g}g F`;
        
        recBoxTitle.textContent = data.meal_plan.summary || "Daily Meal Schedule";
        
        // Build the HTML for the meal plan
        // Build the HTML for the meal plan
        let html = `<div class="rx-results-list" style="margin-top: 10px;">`;
        
        data.meal_plan.meals.forEach((meal) => {
            html += `
                <div class="rx-med-card" style="margin-bottom: 16px; padding: 18px;">
                    <div class="rx-med-header" style="border-bottom: 2px solid var(--ruby-primary); padding-bottom: 8px; margin-bottom: 12px;">
                        <h4 class="rx-med-name" style="font-size: 1.25rem;">${meal.meal_name}</h4>
                    </div>
                    <div class="meal-options-container">
            `;
            
            // Loop through the 3 options for this specific meal
            meal.options.forEach(opt => {
                html += `
                    <div style="margin-bottom: 12px; padding: 12px; background: rgba(255,255,255,0.6); border-radius: 10px; border-left: 4px solid var(--ruby-primary);">
                        <div style="display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px;">
                            <strong style="color: var(--slate-deep); font-size: 1.05rem;">${opt.title}</strong>
                            <span style="font-size: 0.85rem; color: var(--success); font-weight: 800;">${opt.calories} kcal | ${opt.protein}g Pro</span>
                        </div>
                        <ul style="padding-left: 20px; margin: 0; color: var(--slate-muted); font-size: 0.95rem; font-weight: 600;">
                `;
                
                // Loop through the food items for this option
                opt.items.forEach(item => {
                    html += `<li style="margin-bottom: 3px;">${item}</li>`;
                });
                
                html += `</ul></div>`;
            });
            
            html += `</div></div>`;
        });
        
        html += `</div>`;
        recBox.innerHTML = html;

    } catch (e) { 
        alert("Server connection failed."); 
        badge.textContent = "Awaiting Input";
    }
}