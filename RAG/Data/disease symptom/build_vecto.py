# build_symptom_space.py
import json
import numpy as np
from sentence_transformers import SentenceTransformer

META_PATH = "symptom_meta.json"   # chứa symptom_cols, disease2idx, idx2disease
OUT_EMB   = "symptom_vi_embs.npy"
OUT_LIST  = "symptom_vi_list.json"
EMBED_MODEL_NAME = "bkai-foundation-models/vietnamese-bi-encoder"

# 1. Load danh sách triệu chứng chuẩn (tên cột)
with open(META_PATH, "r", encoding="utf-8") as f:
    meta = json.load(f)

symptom_cols = meta["symptom_cols"]   # ví dụ: ["sốt", "ho", "khó thở", ...]

print("📌 Số triệu chứng cần embed:", len(symptom_cols))

# 2. Embed
model = SentenceTransformer(EMBED_MODEL_NAME)
embs = model.encode(symptom_cols, normalize_embeddings=True)

# 3. Lưu lại để inference dùng
np.save(OUT_EMB, embs)
with open(OUT_LIST, "w", encoding="utf-8") as f:
    json.dump(symptom_cols, f, ensure_ascii=False, indent=2)

print("✅ DONE:", OUT_EMB, "và", OUT_LIST)
