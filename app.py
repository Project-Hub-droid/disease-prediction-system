import pandas as pd
import numpy as np
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="Disease Prediction System",
    page_icon="🏥",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header { font-size: 42px; font-weight: bold; color: #2E86AB; text-align: center; padding: 20px 0; }
    .sub-header { font-size: 18px; color: #666; text-align: center; margin-bottom: 30px; }
    .prediction-box { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 25px; border-radius: 15px; color: white; text-align: center; font-size: 28px; font-weight: bold; margin: 20px 0; }
    .severity-mild { background: linear-gradient(135deg, #11998e, #38ef7d); padding: 12px 20px; border-radius: 10px; color: white; font-weight: bold; display: inline-block; }
    .severity-moderate { background: linear-gradient(135deg, #f7971e, #ffd200); padding: 12px 20px; border-radius: 10px; color: white; font-weight: bold; display: inline-block; }
    .severity-severe { background: linear-gradient(135deg, #f953c6, #b91d73); padding: 12px 20px; border-radius: 10px; color: white; font-weight: bold; display: inline-block; }
    .accuracy-box { background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); padding: 15px; border-radius: 10px; color: white; text-align: center; font-weight: bold; margin-bottom: 8px; }
    .cure-card { background: #f8f9fa; border-left: 5px solid #2E86AB; padding: 15px; border-radius: 8px; margin: 10px 0; }
    .symptom-header { font-size: 20px; font-weight: bold; color: #2E86AB; margin: 20px 0 10px 0; }
</style>
""", unsafe_allow_html=True)

# ─── Disease Info Database ───────────────────────────────────────────────────
disease_info = {
    "Fungal infection": {
        "severity": "Mild",
        "specialist": "Dermatologist",
        "medicines": ["Clotrimazole cream", "Fluconazole", "Terbinafine", "Miconazole"],
        "home_remedies": ["Apply tea tree oil", "Keep affected area dry", "Use apple cider vinegar", "Wear loose cotton clothing"],
        "description": "A fungal infection caused by various fungi affecting skin, nails, or mucous membranes."
    },
    "Allergy": {
        "severity": "Mild",
        "specialist": "Allergist / Immunologist",
        "medicines": ["Antihistamines (Cetirizine)", "Loratadine", "Fexofenadine", "Nasal corticosteroids"],
        "home_remedies": ["Avoid allergens", "Use air purifier", "Local honey consumption", "Saline nasal rinse"],
        "description": "An immune system reaction to a foreign substance that's not typically harmful."
    },
    "GERD": {
        "severity": "Moderate",
        "specialist": "Gastroenterologist",
        "medicines": ["Omeprazole", "Pantoprazole", "Ranitidine", "Antacids (Gelusil)"],
        "home_remedies": ["Avoid spicy food", "Eat smaller meals", "Don't lie down after eating", "Elevate head while sleeping"],
        "description": "Gastroesophageal Reflux Disease — stomach acid flows back into the esophagus."
    },
    "Chronic cholestasis": {
        "severity": "Severe",
        "specialist": "Hepatologist / Gastroenterologist",
        "medicines": ["Ursodeoxycholic acid", "Cholestyramine", "Rifampicin", "Vitamin supplements"],
        "home_remedies": ["Avoid alcohol", "Low-fat diet", "Stay hydrated", "Avoid fatty foods"],
        "description": "A condition where bile flow from the liver is reduced or blocked."
    },
    "Drug Reaction": {
        "severity": "Moderate",
        "specialist": "Allergist / General Physician",
        "medicines": ["Stop the offending drug", "Antihistamines", "Corticosteroids", "Epinephrine (severe cases)"],
        "home_remedies": ["Stop the drug immediately", "Cool compress on rash", "Stay hydrated", "Wear loose clothing"],
        "description": "An adverse reaction of the body to a medication."
    },
    "Peptic ulcer diseae": {
        "severity": "Moderate",
        "specialist": "Gastroenterologist",
        "medicines": ["Omeprazole", "Amoxicillin", "Clarithromycin", "Antacids"],
        "home_remedies": ["Avoid spicy food", "Eat cabbage juice", "Avoid NSAIDs", "Reduce stress"],
        "description": "Sores on the lining of stomach, small intestine, or esophagus."
    },
    "AIDS": {
        "severity": "Severe",
        "specialist": "Infectious Disease Specialist",
        "medicines": ["Antiretroviral therapy (ART)", "Tenofovir", "Emtricitabine", "Dolutegravir"],
        "home_remedies": ["Healthy balanced diet", "Regular exercise", "Avoid infections", "Mental health support"],
        "description": "Acquired Immunodeficiency Syndrome caused by HIV virus affecting the immune system."
    },
    "Diabetes ": {
        "severity": "Severe",
        "specialist": "Endocrinologist / Diabetologist",
        "medicines": ["Metformin", "Insulin", "Glipizide", "Sitagliptin"],
        "home_remedies": ["Low sugar diet", "Regular exercise", "Monitor blood sugar", "Avoid processed foods"],
        "description": "A metabolic disease causing high blood sugar due to insulin issues."
    },
    "Gastroenteritis": {
        "severity": "Mild",
        "specialist": "Gastroenterologist / General Physician",
        "medicines": ["ORS (Oral Rehydration Salts)", "Ondansetron", "Loperamide", "Probiotics"],
        "home_remedies": ["Drink plenty of fluids", "BRAT diet (Banana, Rice, Applesauce, Toast)", "Rest", "Avoid dairy"],
        "description": "Inflammation of the stomach and intestines, typically from infection."
    },
    "Bronchial Asthma": {
        "severity": "Moderate",
        "specialist": "Pulmonologist",
        "medicines": ["Salbutamol inhaler", "Budesonide", "Montelukast", "Ipratropium"],
        "home_remedies": ["Avoid triggers", "Steam inhalation", "Breathing exercises", "Ginger tea"],
        "description": "A condition where airways narrow and swell, producing extra mucus."
    },
    "Hypertension ": {
        "severity": "Severe",
        "specialist": "Cardiologist",
        "medicines": ["Amlodipine", "Losartan", "Atenolol", "Hydrochlorothiazide"],
        "home_remedies": ["Low salt diet", "Regular exercise", "Reduce stress", "Avoid alcohol"],
        "description": "High blood pressure — a long-term force of blood against artery walls."
    },
    "Migraine": {
        "severity": "Moderate",
        "specialist": "Neurologist",
        "medicines": ["Sumatriptan", "Ibuprofen", "Topiramate", "Amitriptyline"],
        "home_remedies": ["Rest in dark quiet room", "Cold compress on forehead", "Stay hydrated", "Avoid triggers"],
        "description": "A neurological condition causing severe headaches, often with nausea and sensitivity to light."
    },
    "Cervical spondylosis": {
        "severity": "Moderate",
        "specialist": "Orthopedist / Neurologist",
        "medicines": ["Ibuprofen", "Naproxen", "Muscle relaxants", "Pregabalin"],
        "home_remedies": ["Neck exercises", "Hot/cold compress", "Good posture", "Physiotherapy"],
        "description": "Age-related wear and tear affecting spinal disks in the neck."
    },
    "Paralysis (brain hemorrhage)": {
        "severity": "Severe",
        "specialist": "Neurologist / Neurosurgeon",
        "medicines": ["tPA (clot-busting drug)", "Aspirin", "Blood pressure medications", "Anti-seizure drugs"],
        "home_remedies": ["Physiotherapy", "Speech therapy", "Occupational therapy", "Regular follow-ups"],
        "description": "Loss of muscle function due to bleeding in the brain."
    },
    "Jaundice": {
        "severity": "Moderate",
        "specialist": "Hepatologist / Gastroenterologist",
        "medicines": ["Ursodeoxycholic acid", "Cholestyramine", "Treat underlying cause", "Vitamin supplements"],
        "home_remedies": ["Drink sugarcane juice", "Eat papaya", "Stay hydrated", "Avoid alcohol"],
        "description": "Yellowing of skin and eyes caused by high bilirubin levels."
    },
    "Malaria": {
        "severity": "Severe",
        "specialist": "Infectious Disease Specialist",
        "medicines": ["Chloroquine", "Artemether-Lumefantrine", "Quinine", "Primaquine"],
        "home_remedies": ["Stay hydrated", "Rest", "Fever management with cold compress", "Neem leaves tea"],
        "description": "A mosquito-borne disease caused by Plasmodium parasites."
    },
    "Chicken pox": {
        "severity": "Mild",
        "specialist": "Dermatologist / General Physician",
        "medicines": ["Acyclovir", "Calamine lotion", "Antihistamines", "Paracetamol"],
        "home_remedies": ["Oatmeal baths", "Trim fingernails", "Wear loose clothing", "Apply calamine lotion"],
        "description": "A highly contagious viral infection causing itchy blister-like rash."
    },
    "Dengue": {
        "severity": "Severe",
        "specialist": "Infectious Disease Specialist",
        "medicines": ["Paracetamol", "IV fluids", "Platelet transfusion (severe)", "Avoid Aspirin/NSAIDs"],
        "home_remedies": ["Papaya leaf juice", "Stay hydrated", "Rest", "Coconut water"],
        "description": "A mosquito-borne viral infection causing flu-like illness."
    },
    "Typhoid": {
        "severity": "Severe",
        "specialist": "Infectious Disease Specialist",
        "medicines": ["Azithromycin", "Ciprofloxacin", "Ceftriaxone", "Chloramphenicol"],
        "home_remedies": ["Drink boiled water", "Eat soft easily digestible food", "Rest", "Stay hydrated"],
        "description": "A bacterial infection caused by Salmonella typhi spread through food/water."
    },
    "hepatitis A": {
        "severity": "Moderate",
        "specialist": "Hepatologist",
        "medicines": ["Supportive care", "Rest", "Adequate nutrition", "Vaccination for prevention"],
        "home_remedies": ["Avoid alcohol", "Rest", "Stay hydrated", "Eat light meals"],
        "description": "A viral liver infection spread through contaminated food and water."
    },
    "Hepatitis B": {
        "severity": "Severe",
        "specialist": "Hepatologist",
        "medicines": ["Tenofovir", "Entecavir", "Peginterferon alfa", "Lamivudine"],
        "home_remedies": ["Avoid alcohol", "Healthy diet", "Regular monitoring", "Avoid sharing needles"],
        "description": "A serious liver infection caused by Hepatitis B virus."
    },
    "Hepatitis C": {
        "severity": "Severe",
        "specialist": "Hepatologist",
        "medicines": ["Sofosbuvir", "Ledipasvir", "Daclatasvir", "Ribavirin"],
        "home_remedies": ["Avoid alcohol", "Healthy diet", "Exercise regularly", "Avoid liver-toxic substances"],
        "description": "A viral infection causing liver inflammation, sometimes leading to cirrhosis."
    },
    "Hepatitis D": {
        "severity": "Severe",
        "specialist": "Hepatologist",
        "medicines": ["Peginterferon alfa", "Supportive care", "Hepatitis B treatment", "Liver transplant (severe)"],
        "home_remedies": ["Avoid alcohol", "Nutritious diet", "Regular check-ups", "Prevent Hepatitis B"],
        "description": "A liver infection that only occurs with Hepatitis B co-infection."
    },
    "Hepatitis E": {
        "severity": "Moderate",
        "specialist": "Hepatologist / General Physician",
        "medicines": ["Supportive care", "Rest", "Ribavirin (severe)", "IV fluids"],
        "home_remedies": ["Drink clean water", "Eat hygienic food", "Rest", "Stay hydrated"],
        "description": "A liver disease caused by Hepatitis E virus spread through contaminated water."
    },
    "Alcoholic hepatitis": {
        "severity": "Severe",
        "specialist": "Hepatologist",
        "medicines": ["Prednisolone", "Pentoxifylline", "Nutritional support", "Vitamin supplements"],
        "home_remedies": ["Stop alcohol completely", "Nutritious diet", "Stay hydrated", "Rest"],
        "description": "Liver inflammation caused by excessive alcohol consumption."
    },
    "Tuberculosis": {
        "severity": "Severe",
        "specialist": "Pulmonologist / Infectious Disease Specialist",
        "medicines": ["Isoniazid", "Rifampicin", "Pyrazinamide", "Ethambutol"],
        "home_remedies": ["Eat nutritious food", "Get sunlight exposure", "Rest", "Avoid spreading to others"],
        "description": "A serious bacterial infection mainly affecting the lungs."
    },
    "Common Cold": {
        "severity": "Mild",
        "specialist": "General Physician",
        "medicines": ["Paracetamol", "Cetirizine", "Nasal decongestants", "Cough syrup"],
        "home_remedies": ["Honey and ginger tea", "Steam inhalation", "Rest", "Stay hydrated"],
        "description": "A viral infection of nose and throat caused by rhinovirus."
    },
    "Pneumonia": {
        "severity": "Severe",
        "specialist": "Pulmonologist",
        "medicines": ["Amoxicillin", "Azithromycin", "Levofloxacin", "Ceftriaxone"],
        "home_remedies": ["Rest", "Stay hydrated", "Warm soups", "Breathing exercises"],
        "description": "Infection that inflames air sacs in one or both lungs."
    },
    "Dimorphic hemmorhoids(piles)": {
        "severity": "Mild",
        "specialist": "Proctologist / Gastroenterologist",
        "medicines": ["Sitz baths", "Hydrocortisone cream", "Fiber supplements", "Hemorrhoid cream"],
        "home_remedies": ["High fiber diet", "Sitz baths", "Stay hydrated", "Avoid straining"],
        "description": "Swollen veins in rectum or anus causing discomfort and bleeding."
    },
    "Heart attack": {
        "severity": "Severe",
        "specialist": "Cardiologist",
        "medicines": ["Aspirin", "Thrombolytics", "Beta-blockers", "ACE inhibitors"],
        "home_remedies": ["Call emergency immediately", "Chew aspirin", "Rest", "Loosen tight clothing"],
        "description": "Blockage of blood flow to the heart muscle — medical emergency!"
    },
    "Varicose veins": {
        "severity": "Mild",
        "specialist": "Vascular Surgeon",
        "medicines": ["Compression stockings", "Diosmin", "Sclerotherapy", "Laser treatment"],
        "home_remedies": ["Elevate legs", "Exercise regularly", "Avoid prolonged standing", "Compression stockings"],
        "description": "Enlarged, twisted veins usually appearing in legs."
    },
    "Hypothyroidism": {
        "severity": "Moderate",
        "specialist": "Endocrinologist",
        "medicines": ["Levothyroxine", "Thyroid hormone replacement", "Regular TSH monitoring"],
        "home_remedies": ["Iodine-rich diet", "Selenium-rich foods", "Regular exercise", "Avoid soy excess"],
        "description": "Underactive thyroid gland not producing enough thyroid hormone."
    },
    "Hyperthyroidism": {
        "severity": "Moderate",
        "specialist": "Endocrinologist",
        "medicines": ["Methimazole", "Propylthiouracil", "Beta-blockers", "Radioactive iodine"],
        "home_remedies": ["Avoid iodine-rich foods", "Manage stress", "Regular exercise", "Balanced diet"],
        "description": "Overactive thyroid producing too much thyroid hormone."
    },
    "Hypoglycemia": {
        "severity": "Moderate",
        "specialist": "Endocrinologist / Diabetologist",
        "medicines": ["Glucose tablets", "Glucagon injection", "Dextrose IV", "Adjust diabetes medication"],
        "home_remedies": ["Eat glucose/sugar immediately", "Fruit juice", "Regular small meals", "Monitor blood sugar"],
        "description": "Low blood sugar level that can cause shakiness, confusion, and fainting."
    },
    "Osteoarthristis": {
        "severity": "Moderate",
        "specialist": "Orthopedist / Rheumatologist",
        "medicines": ["Ibuprofen", "Naproxen", "Acetaminophen", "Glucosamine supplements"],
        "home_remedies": ["Hot/cold therapy", "Gentle exercise", "Weight management", "Turmeric milk"],
        "description": "Degenerative joint disease causing cartilage breakdown."
    },
    "Arthritis": {
        "severity": "Moderate",
        "specialist": "Rheumatologist",
        "medicines": ["Methotrexate", "Ibuprofen", "Hydroxychloroquine", "Corticosteroids"],
        "home_remedies": ["Turmeric milk", "Gentle exercise", "Hot/cold compress", "Fish oil supplements"],
        "description": "Inflammation of joints causing pain, stiffness, and swelling."
    },
    "(vertigo) Paroymsal  Positional Vertigo": {
        "severity": "Mild",
        "specialist": "ENT Specialist / Neurologist",
        "medicines": ["Meclizine", "Dimenhydrinate", "Betahistine", "Prochlorperazine"],
        "home_remedies": ["Epley maneuver", "Avoid sudden head movements", "Sleep with head elevated", "Stay hydrated"],
        "description": "A sensation of spinning dizziness caused by inner ear issues."
    },
    "Acne": {
        "severity": "Mild",
        "specialist": "Dermatologist",
        "medicines": ["Benzoyl peroxide", "Clindamycin gel", "Tretinoin", "Doxycycline"],
        "home_remedies": ["Tea tree oil", "Aloe vera gel", "Keep face clean", "Avoid touching face"],
        "description": "A skin condition causing pimples, blackheads and whiteheads."
    },
    "Urinary tract infection": {
        "severity": "Moderate",
        "specialist": "Urologist / General Physician",
        "medicines": ["Nitrofurantoin", "Trimethoprim", "Ciprofloxacin", "Fosfomycin"],
        "home_remedies": ["Drink plenty of water", "Cranberry juice", "Avoid holding urine", "Maintain hygiene"],
        "description": "An infection in any part of the urinary system caused by bacteria."
    },
    "Psoriasis": {
        "severity": "Moderate",
        "specialist": "Dermatologist",
        "medicines": ["Methotrexate", "Cyclosporine", "Biologics (Adalimumab)", "Topical corticosteroids"],
        "home_remedies": ["Moisturize regularly", "Oatmeal baths", "Avoid triggers", "Sunlight exposure"],
        "description": "A chronic skin condition causing rapid skin cell buildup forming scales and red patches."
    },
    "Impetigo": {
        "severity": "Mild",
        "specialist": "Dermatologist / General Physician",
        "medicines": ["Mupirocin cream", "Retapamulin", "Amoxicillin-clavulanate", "Cefalexin"],
        "home_remedies": ["Keep area clean", "Warm soapy water wash", "Don't scratch", "Avoid contact with others"],
        "description": "A highly contagious bacterial skin infection causing red sores."
    }
}

# ─── Load and prepare data ───────────────────────────────────────────────────
@st.cache_data
def load_data():
    train = pd.read_csv('Training.csv').dropna(axis=1)
    test = pd.read_csv('Testing.csv').dropna(axis=1)
    encoder = LabelEncoder()
    train['prognosis'] = encoder.fit_transform(train['prognosis'])
    test['prognosis'] = encoder.transform(test['prognosis'])
    X_train = train.drop('prognosis', axis=1)
    y_train = train['prognosis']
    X_test = test.drop('prognosis', axis=1)
    y_test = test['prognosis']
    symptoms = X_train.columns.tolist()
    return X_train, y_train, X_test, y_test, encoder, symptoms

@st.cache_resource
def train_models(X_train, y_train, X_test, y_test):
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(kernel='linear', probability=True, random_state=42),
        "Naive Bayes": GaussianNB()
    }
    trained, accuracies = {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test)) * 100
        trained[name] = model
        accuracies[name] = acc
    return trained, accuracies

# ─── Main App ────────────────────────────────────────────────────────────────
def main():
    st.markdown('<div class="main-header">🏥 Disease Prediction System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Select your symptoms and get instant disease prediction with treatment guide</div>', unsafe_allow_html=True)

    with st.spinner("Loading data and training models..."):
        X_train, y_train, X_test, y_test, encoder, symptoms = load_data()
        trained_models, accuracies = train_models(X_train, y_train, X_test, y_test)

    # Sidebar
    st.sidebar.title("⚙️ Settings")
    selected_model = st.sidebar.selectbox("Choose ML Model",
        ["Random Forest", "SVM", "Naive Bayes", "All Models (Voting)"])

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Model Accuracies")
    for name, acc in accuracies.items():
        st.sidebar.markdown(f'<div class="accuracy-box">{name}: {acc:.1f}%</div>', unsafe_allow_html=True)
        st.sidebar.markdown("")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 👤 Built By")
    st.sidebar.markdown("**Ashutosh Jaiswal**")
    st.sidebar.markdown("B.Tech CSE (AI/ML)")
    st.sidebar.markdown("🔗 github.com/Project-Hub-droid")

    # Symptom selection
    st.markdown('<div class="symptom-header">📋 Select Your Symptoms</div>', unsafe_allow_html=True)
    st.markdown("Choose all symptoms you are experiencing:")

    formatted_symptoms = [s.replace('_', ' ').title() for s in symptoms]
    symptom_map = dict(zip(formatted_symptoms, symptoms))

    col1, col2, col3, col4 = st.columns(4)
    cols = [col1, col2, col3, col4]
    selected_symptoms = []
    for i, (fmt, raw) in enumerate(zip(formatted_symptoms, symptoms)):
        with cols[i % 4]:
            if st.checkbox(fmt, key=raw):
                selected_symptoms.append(raw)

    st.markdown("---")

    col_btn, _ = st.columns([1, 5])
    with col_btn:
        predict_clicked = st.button("🔍 Predict Disease", type="primary", use_container_width=True)

    if predict_clicked:
        if len(selected_symptoms) == 0:
            st.warning("⚠️ Please select at least one symptom before predicting!")
        else:
            input_data = pd.DataFrame(np.zeros((1, len(symptoms))), columns=symptoms)
            for symptom in selected_symptoms:
                input_data[symptom] = 1

            st.markdown("---")
            st.markdown("## 🎯 Prediction Results")

            # Get prediction
            if selected_model == "All Models (Voting)":
                predictions = [m.predict(input_data)[0] for m in trained_models.values()]
                final_pred = max(set(predictions), key=predictions.count)
                disease = encoder.inverse_transform([final_pred])[0]
                confidence = None
            else:
                model = trained_models[selected_model]
                final_pred = model.predict(input_data)[0]
                disease = encoder.inverse_transform([final_pred])[0]
                confidence = max(model.predict_proba(input_data)[0]) * 100 if hasattr(model, 'predict_proba') else accuracies[selected_model]

            # Disease prediction box
            st.markdown(f'<div class="prediction-box">🩺 {disease}</div>', unsafe_allow_html=True)

            if confidence:
                st.markdown(f"### Confidence: {confidence:.1f}%")
                st.progress(confidence / 100)

            # All models voting results
            if selected_model == "All Models (Voting)":
                st.markdown("### Individual Model Predictions:")
                c1, c2, c3 = st.columns(3)
                for i, (name, model) in enumerate(trained_models.items()):
                    pred = model.predict(input_data)[0]
                    d = encoder.inverse_transform([pred])[0]
                    with [c1, c2, c3][i]:
                        st.info(f"**{name}**\n\n{d}")

            # ── Disease Info & Cure Section ──
            info = disease_info.get(disease)
            if info:
                st.markdown("---")
                st.markdown("## 💊 Disease Information & Treatment Guide")

                # Severity + Specialist
                col_sev, col_spec = st.columns(2)
                with col_sev:
                    sev = info['severity']
                    css_class = f"severity-{sev.lower()}"
                    st.markdown("**⚠️ Severity Level:**")
                    st.markdown(f'<div class="{css_class}">{"🟢" if sev=="Mild" else "🟡" if sev=="Moderate" else "🔴"} {sev}</div>', unsafe_allow_html=True)
                with col_spec:
                    st.markdown("**👨‍⚕️ Consult:**")
                    st.info(f"🏥 {info['specialist']}")

                st.markdown(f"**📖 About:** {info['description']}")
                st.markdown("---")

                col_med, col_home = st.columns(2)
                with col_med:
                    st.markdown("### 💊 Recommended Medicines")
                    st.markdown('<div class="cure-card">', unsafe_allow_html=True)
                    for med in info['medicines']:
                        st.markdown(f"✅ {med}")
                    st.markdown('</div>', unsafe_allow_html=True)

                with col_home:
                    st.markdown("### 🏠 Home Remedies")
                    st.markdown('<div class="cure-card">', unsafe_allow_html=True)
                    for remedy in info['home_remedies']:
                        st.markdown(f"🌿 {remedy}")
                    st.markdown('</div>', unsafe_allow_html=True)

            # Symptoms summary
            st.markdown("---")
            st.markdown("### 📝 Symptoms You Selected:")
            symptom_text = ", ".join([s.replace('_', ' ').title() for s in selected_symptoms])
            st.info(f"**{len(selected_symptoms)} symptoms:** {symptom_text}")

            st.warning("⚠️ **Medical Disclaimer:** This prediction is for educational purposes only. Always consult a qualified doctor for proper medical diagnosis and treatment.")

    else:
        st.info("👆 Select your symptoms from the checkboxes above and click **Predict Disease**")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Symptoms", len(symptoms))
        with col2:
            st.metric("Diseases Covered", len(encoder.classes_))
        with col3:
            st.metric("ML Models", "3")

if __name__ == "__main__":
    main()