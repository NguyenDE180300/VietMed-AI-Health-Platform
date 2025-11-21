import pandas as pd
import json

SYM_OUT = "translations.json"
SYMPTOMS_CSV = "translated_symptoms.csv"
DISEASES_CSV = "translated_diseases.csv"

def build_translation_json():
    symptom_en2vi = {}
    symptom_vi2en = {}
    disease_en2vi = {}

    # Load symptoms
    df_s = pd.read_csv(SYMPTOMS_CSV)
    for en, vi in zip(df_s["symptom_en"], df_s["symptom_vi"]):
        symptom_en2vi[en] = vi
        symptom_vi2en[vi.lower()] = en

    # Load diseases
    df_d = pd.read_csv(DISEASES_CSV)
    for en, vi in zip(df_d["disease_en"], df_d["disease_vi"]):
        disease_en2vi[en] = vi

    final = {
        "symptom_en2vi": symptom_en2vi,
        "symptom_vi2en": symptom_vi2en,
        "disease_en2vi": disease_en2vi,
    }

    with open(SYM_OUT, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)

    print("🎉 Saved:", SYM_OUT)

build_translation_json()
