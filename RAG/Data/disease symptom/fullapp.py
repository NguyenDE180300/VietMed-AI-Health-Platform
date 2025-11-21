# -*- coding: utf-8 -*-
import os
import json
from typing import Dict, List, Tuple, Set, Optional

import faiss
import numpy as np
import pandas as pd

from dotenv import load_dotenv
from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

import torch
import torch.nn as nn

import uuid
from typing import Dict, List

# ============ CONFIG ============

# Lưu history theo session_id (id_response)
consult_sessions: Dict[str, List[Dict[str, str]]] = {}

# --- Doctor RAG ---
FAISS_INDEX_PATH = "doctor_index.faiss"
METADATA_PATH = "doctor_metadata.parquet"

# --- Symptom retriever ---
META_PATH = "symptom_meta.json"
MODEL_WEIGHTS = "symptom_mlp.pt"

SYM_EMB_PATH = "symptom_vi_embs.npy"
SYM_LIST_PATH = "symptom_vi_list.json"

# --- Shared LLM models ---
EMBED_MODEL_NAME = "bkai-foundation-models/vietnamese-bi-encoder"
CHAT_MODEL = "gemini-flash-latest"

TOP_K_DISEASES = 20
SYM_THRESHOLD = 0.75

SYSTEM_PROMPT_DOCTOR = '''Bạn là trợ lý gợi ý bác sĩ từ hệ thống Vinmec.
Chỉ dựa trên thông tin trong CONTEXT để trả lời.
Hãy gợi ý vài bác sĩ phù hợp nhất, giải thích ngắn gọn lý do, và đưa kèm tên khoa / bệnh viện.
Không bịa thêm bác sĩ không có trong context.'''

FINAL_SYSTEM_PROMPT = """
Bạn là trợ lý y khoa tổng hợp, nói tiếng Việt.
Bạn KHÔNG phải bác sĩ, KHÔNG chẩn đoán chính thức, KHÔNG kê toa thuốc.
Nhiệm vụ là:
- Giải thích sơ bộ các khả năng bệnh dựa trên dữ liệu hệ thống cung cấp.
- Gợi ý khi nào nên đi khám, khi nào nên đi cấp cứu.
- Gợi ý một vài bác sĩ/phòng khám phù hợp (nếu có).

Luôn kết thúc bằng câu:
"Đây không phải chẩn đoán y khoa chính thức. Bạn cần gặp bác sĩ nếu triệu chứng kéo dài hoặc nặng lên."
"""


# ============ INIT GEMINI ============

def init_gemini():
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Chưa thấy biến môi trường GOOGLE_API_KEY. Hãy set trong .env")
    genai.configure(api_key=api_key)
    print("🔑 Đã config Gemini.")


# ============ UTIL: CLEAN JSON TỪ LLM ============

def clean_json_from_llm(text: str) -> str:
    """
    Loại bỏ ```json ...``` wrapper nếu có, để json.loads không lỗi.
    """
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:].strip()
    return t


# ============ DOCTOR RAG: EMBEDDING MODEL (BKAI) ============

_embed_model_doctor: Optional[SentenceTransformer] = None


def get_embed_model_doctor() -> SentenceTransformer:
    global _embed_model_doctor
    if _embed_model_doctor is None:
        print(f"Đang load embedding model (doctor): {EMBED_MODEL_NAME} ...")
        _embed_model_doctor = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model_doctor


def embed_query_doctor(text: str) -> np.ndarray:
    model = get_embed_model_doctor()
    emb = model.encode(text, convert_to_numpy=True, normalize_embeddings=False)
    emb = emb.astype("float32")
    return emb[np.newaxis, :]  # (1, dim)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype("float32")
    b = b.astype("float32")
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


# ============ DOCTOR RAG: LOAD INDEX ============

_index_doctor: Optional[faiss.Index] = None
_df_doctor: Optional[pd.DataFrame] = None

def load_index_and_meta_doctor():
    global _index_doctor, _df_doctor
    if _index_doctor is None or _df_doctor is None:
        print(f"Đang load FAISS index (doctor) từ: {FAISS_INDEX_PATH}")
        _index_doctor = faiss.read_index(FAISS_INDEX_PATH)

        print(f"Đang load metadata doctor từ: {METADATA_PATH}")
        _df_doctor = pd.read_parquet(METADATA_PATH)

        print(f"Đã load xong index & metadata bác sĩ. Số bác sĩ: {len(_df_doctor)}")
    return _index_doctor, _df_doctor


def search_doctors(query: str, top_k: int = 40):
    index, df = load_index_and_meta_doctor()

    q_vec = embed_query_doctor(query)  # (1, dim)
    q = q_vec[0]

    distances, indices = index.search(q_vec, top_k)

    results = []
    for rank, idx in enumerate(indices[0]):
        if idx < 0 or idx >= len(df):
            continue

        row = df.iloc[idx]
        doc_vec = index.reconstruct(int(idx))
        cos_sim = cosine_similarity(q, doc_vec)

        results.append({
            "rank": rank + 1,
            "distance": float(distances[0][rank]),
            "cosine_similarity": cos_sim,
            "name": row.get("name_profile") or row.get("name_list"),
            "chuyen_khoa": row.get("chuyen_khoa"),
            "noi_lam_viec": row.get("noi_lam_viec"),
            "url": row.get("url"),
            "chunk_text": row.get("chunk_text"),
        })
    return results


# ============ SYMPTOM RETRIEVER: MLP MODEL ============

class SymptomMLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DeepDiseaseRetrieverVI:
    def __init__(
        self,
        model_path: str = MODEL_WEIGHTS,
        meta_path: str = META_PATH,
        device: Optional[torch.device] = None,
    ):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        self.symptom_cols: List[str] = meta["symptom_cols"]
        self.disease2idx: Dict[str, int] = {k: int(v) for k, v in meta["disease2idx"].items()}
        self.idx2disease: Dict[int, str] = {int(k): v for k, v in meta["idx2disease"].items()}

        input_dim = len(self.symptom_cols)
        num_classes = len(self.disease2idx)

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        ckpt = torch.load(model_path, map_location=device)
        self.model = SymptomMLP(input_dim=input_dim, num_classes=num_classes)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(device)
        self.model.eval()

    def _vectorize(self, symptom_dict: Dict[str, int]) -> torch.Tensor:
        vec = [float(symptom_dict.get(name, 0)) for name in self.symptom_cols]
        x = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)
        return x.to(self.device)

    def predict_top_k(self, symptom_dict: Dict[str, int], k: int = TOP_K_DISEASES) -> List[Tuple[str, float]]:
        x = self._vectorize(symptom_dict)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

        k = min(k, len(probs))
        idx_sorted = probs.argsort()[-k:][::-1]

        results: List[Tuple[str, float]] = []
        for idx in idx_sorted:
            disease_vi = self.idx2disease[int(idx)]
            results.append((disease_vi, float(probs[idx])))
        return results


# ============ SYMPTOM EMBEDDING + PIPELINE ============

_sym_embed_model: Optional[SentenceTransformer] = None
_sym_embs: Optional[np.ndarray] = None
_sym_list: Optional[List[str]] = None
_sym_cols: Optional[List[str]] = None
_retriever: Optional[DeepDiseaseRetrieverVI] = None


def load_or_build_symptom_embedding() -> Tuple[SentenceTransformer, np.ndarray, List[str], List[str]]:
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    symptom_cols: List[str] = meta["symptom_cols"]
    print(f"📌 Số triệu chứng (từ meta): {len(symptom_cols)}")

    model = SentenceTransformer(EMBED_MODEL_NAME)

    if os.path.exists(SYM_EMB_PATH) and os.path.exists(SYM_LIST_PATH):
        symptom_embs = np.load(SYM_EMB_PATH)
        with open(SYM_LIST_PATH, "r", encoding="utf-8") as f:
            symptom_list = json.load(f)

        if len(symptom_list) != len(symptom_cols):
            print("⚠️ symptom_vi_list.json không khớp meta, sẽ build lại embedding.")
        else:
            print("✅ Đã load embedding triệu chứng từ file.")
            return model, symptom_embs, symptom_list, symptom_cols

    print("🔨 Đang build embedding triệu chứng từ meta...")
    symptom_list = symptom_cols[:]

    symptom_embs = model.encode(symptom_list, normalize_embeddings=True)
    np.save(SYM_EMB_PATH, symptom_embs)
    with open(SYM_LIST_PATH, "w", encoding="utf-8") as f:
        json.dump(symptom_list, f, ensure_ascii=False, indent=2)

    print("💾 Đã lưu embedding triệu chứng và danh sách triệu chứng.")
    return model, symptom_embs, symptom_list, symptom_cols


def normalize_symptom_texts_to_canon(
    symptom_texts: List[str],
    embed_model: SentenceTransformer,
    symptom_embs: np.ndarray,
    symptom_list: List[str],
    threshold: float = SYM_THRESHOLD,
) -> Set[str]:
    if not symptom_texts:
        return set()

    q_embs = embed_model.encode(symptom_texts, normalize_embeddings=True)
    canon_on: Set[str] = set()

    for q in q_embs:
        sims = symptom_embs @ q
        idx = int(sims.argmax())
        best_sim = float(sims[idx])
        if best_sim >= threshold:
            canon_name = symptom_list[idx]
            canon_on.add(canon_name)

    return canon_on


def build_symptom_vector(symptom_cols: List[str], canon_on: Set[str]) -> Dict[str, int]:
    return {name: (1 if name in canon_on else 0) for name in symptom_cols}


def init_symptom_pipeline():
    global _retriever, _sym_embed_model, _sym_embs, _sym_list, _sym_cols
    if _retriever is None:
        _retriever = DeepDiseaseRetrieverVI()
    if _sym_embed_model is None:
        _sym_embed_model, _sym_embs, _sym_list, _sym_cols = load_or_build_symptom_embedding()


def extract_symptom_texts_llm(user_text: str) -> List[str]:
    prompt = f"""
Bạn là hệ thống trích xuất triệu chứng y khoa.

Người dùng mô tả:
\"\"\"{user_text}\"\"\"


Nhiệm vụ:
1. Trích ra các triệu chứng chính mà người dùng đang gặp, dưới dạng cụm từ ngắn, tiếng Việt.
2. Không suy đoán triệu chứng mà người dùng KHÔNG nêu.
3. Trả về đúng JSON với format sau (không thêm text ngoài JSON):

{{
  "trieu_chung_text": [
    "triệu chứng 1",
    "triệu chứng 2"
  ]
}}
"""
    model = genai.GenerativeModel(CHAT_MODEL)

    try:
        resp = model.generate_content(prompt)
        raw = resp.text
    except Exception as e:
        print("⚠️ Lỗi gọi Gemini trong extract_symptom_texts_llm:", e)
        return []

    try:
        cleaned = clean_json_from_llm(raw)
        data = json.loads(cleaned)
        tri_list = data.get("trieu_chung_text", [])
        if not isinstance(tri_list, list):
            return []
        tri_list = [str(t).strip() for t in tri_list if isinstance(t, str)]
        return tri_list
    except Exception as e:
        print("⚠️ Lỗi parse JSON triệu chứng từ LLM:", e)
        print("Raw LLM output:", raw)
        return []


def retrieve_docs_for_diseases(disease_names: List[str]) -> Dict[str, List[str]]:
    # TODO: hook RAG thực sự, hiện để trống
    return {name: [] for name in disease_names}


def run_symptom_triage(user_text: str, top_k: int = TOP_K_DISEASES) -> Dict:
    init_symptom_pipeline()

    symptom_texts = extract_symptom_texts_llm(user_text)

    canon_on = normalize_symptom_texts_to_canon(
        symptom_texts,
        embed_model=_sym_embed_model,
        symptom_embs=_sym_embs,
        symptom_list=_sym_list,
        threshold=SYM_THRESHOLD,
    )

    symptom_dict = build_symptom_vector(_sym_cols, canon_on)

    top_diseases_raw = _retriever.predict_top_k(symptom_dict, k=top_k)
    top_diseases = [
        {"name": name, "score": float(prob)}
        for (name, prob) in top_diseases_raw
    ]

    disease_names = [d["name"] for d in top_diseases]
    docs_by_disease = retrieve_docs_for_diseases(disease_names)

    return {
        "symptom_texts": symptom_texts,
        "canon_symptoms": list(canon_on),
        "symptom_dict": symptom_dict,
        "top_diseases": top_diseases,
        "docs_by_disease": docs_by_disease,
    }


# ============ ROUTER LLM (LLM #1) ============

ROUTER_PROMPT = """
Bạn là router cho hệ thống y tế (AI agent).

Người dùng vừa nói:
\"\"\"{user_text}\"\"\"


NHIỆM VỤ:
1. Xác định intent:
   - "symptom_triage": người dùng mô tả triệu chứng, cần tư vấn sàng lọc bệnh.
   - "doctor_suggestion": người dùng chủ yếu muốn tìm bác sĩ/phòng khám phù hợp.
   - "both": vừa mô tả triệu chứng vừa hỏi nên đi khám ở đâu / gặp bác sĩ nào.
   - "other": không thuộc 3 loại trên.

2. Cho biết có cần:
   - need_symptom_triage: true/false
   - need_doctor_suggestion: true/false

3. Tóm tắt triệu chứng chính trong 1–2 câu ngắn (symptom_brief).
4. Nếu có thể, gợi ý "suggested_specialty".
5. Nếu có nhắc đến địa điểm, ghi vào "location_hint", nếu không rõ để chuỗi rỗng.
6. Ước lượng mức độ khẩn cấp "urgency_level": "emergency" / "urgent" / "normal".

Trả về ĐÚNG JSON, không thêm text khác, format:

{
  "intent": "...",
  "need_symptom_triage": true,
  "need_doctor_suggestion": true,
  "symptom_brief": "...",
  "suggested_specialty": "...",
  "location_hint": "...",
  "urgency_level": "normal"
}
"""


def classify_request(user_text: str) -> Dict:
    model = genai.GenerativeModel(CHAT_MODEL)
    prompt = ROUTER_PROMPT.replace("{user_text}", user_text)

    try:
        resp = model.generate_content(prompt)
        raw = resp.text
    except Exception as e:
        print("⚠️ Lỗi gọi Gemini trong classify_request:", e)
        # fallback safe
        return {
            "intent": "symptom_triage",
            "need_symptom_triage": True,
            "need_doctor_suggestion": False,
            "symptom_brief": user_text[:200],
            "suggested_specialty": "",
            "location_hint": "",
            "urgency_level": "normal",
        }

    try:
        cleaned = clean_json_from_llm(raw)
        data = json.loads(cleaned)
        return data
    except Exception as e:
        print("⚠️ Lỗi parse JSON router:", e)
        print("Raw:", raw)
        return {
            "intent": "symptom_triage",
            "need_symptom_triage": True,
            "need_doctor_suggestion": False,
            "symptom_brief": user_text[:200],
            "suggested_specialty": "",
            "location_hint": "",
            "urgency_level": "normal",
        }



# ============ DOCTOR RAG WRAPPER ============

def run_doctor_suggestion(user_question: str, top_k: int = 20) -> Dict:
    results = search_doctors(user_question, top_k=top_k)

    doctors_brief = [
        {
            "rank": r["rank"],
            "name": r["name"],
            "chuyen_khoa": r["chuyen_khoa"],
            "noi_lam_viec": r["noi_lam_viec"],
            "url": r["url"],
            "cosine_similarity": r["cosine_similarity"],
        }
        for r in results
    ]

    return {
        "raw_results": results,
        "doctors": doctors_brief,
    }


# ============ LLM #2: FINAL ANSWER ============

def generate_final_answer(
    user_text: str,
    router_info: Dict,
    triage_info: Optional[Dict],
    doctor_info: Optional[Dict],
    history: Optional[List[Dict[str, str]]] = None,
) -> str:
    lines = []

    # thêm lịch sử hội thoại vào context
    if history:
        lines.append("=== LỊCH SỬ HỘI THOẠI TRƯỚC ĐÓ ===")
        for turn in history[-6:]:  # lấy vài turn gần nhất
            prefix = "Người dùng" if turn["role"] == "user" else "Trợ lý"
            lines.append(f"{prefix}: {turn['text']}")
        lines.append("")

    lines.append("=== THÔNG TIN NGƯỜI DÙNG NÓI LẦN NÀY ===")
    lines.append(user_text)
    lines.append("")

    lines.append("=== ROUTER DECISION ===")
    lines.append(json.dumps(router_info, ensure_ascii=False, indent=2))
    lines.append("")

    if triage_info is not None:
        lines.append("=== TRIỆU CHỨNG & BỆNH (TỪ MÔ HÌNH) ===")
        if triage_info["symptom_texts"]:
            lines.append("Triệu chứng free-text do LLM trích:")
            for t in triage_info["symptom_texts"]:
                lines.append(f" - {t}")
            lines.append("")
        if triage_info["canon_symptoms"]:
            lines.append("Triệu chứng chuẩn hoá (1 = có):")
            for name in triage_info["canon_symptoms"]:
                lines.append(f" - {name}")
            lines.append("")

        lines.append("Top bệnh (KHÔNG phải chẩn đoán, chỉ là điểm mô hình):")
        for i, d in enumerate(triage_info["top_diseases"][:10], start=1):
            lines.append(f"{i}. {d['name']}  (score: {d['score']:.3f})")
        lines.append("")

    if doctor_info is not None and doctor_info.get("doctors"):
        lines.append("=== DANH SÁCH BÁC SĨ GỢI Ý (TỪ HỆ THỐNG) ===")
        for doc in doctor_info["doctors"][:10]:
            lines.append(
                f"- #{doc['rank']} {doc['name']} | {doc['chuyen_khoa']} | {doc['noi_lam_viec']} "
                f"(similarity: {doc['cosine_similarity']:.3f})"
            )
        lines.append("")

    context = "\n".join(lines)

    user_guidance = """
YÊU CẦU ĐẦU RA:

1. Nói lại ngắn gọn người dùng đang gặp vấn đề gì (cả theo lịch sử nếu có).
2. Giải thích 2–5 khả năng bệnh (dùng danh sách bệnh từ “Top bệnh”, ưu tiên các bệnh có score cao).
3. Liệt kê các dấu hiệu nguy hiểm nếu có.
4. Đưa ra khuyến nghị:
   - Khi nào nên đi khám ngay trong 24–48h.
   - Khi nào có thể theo dõi thêm tại nhà.
5. Nếu có danh sách bác sĩ, gợi ý 2–5 bác sĩ phù hợp.
6. Trả lời bằng tiếng Việt, dễ hiểu, không nhắc đến “mô hình”, “MLP” hay “AI”.
7. Kết thúc bằng câu:
   "Đây không phải chẩn đoán y khoa chính thức. Bạn cần gặp bác sĩ nếu triệu chứng kéo dài hoặc nặng lên."
"""

    model = genai.GenerativeModel(
        model_name=CHAT_MODEL,
        system_instruction=FINAL_SYSTEM_PROMPT,
    )
    prompt = f"{context}\n\n{user_guidance}"

    try:
        resp = model.generate_content(prompt)
        return resp.text.strip()
    except Exception as e:
        print("⚠️ Lỗi khi gọi Gemini trong generate_final_answer:", e)
        return (
            "Xin lỗi, hệ thống không thể tạo tư vấn chi tiết cho câu hỏi này vì lý do an toàn. "
            "Bạn nên gặp bác sĩ hoặc đến cơ sở y tế gần nhất để được thăm khám trực tiếp."
        )



# ============ FLASK APP ============

app = Flask(__name__)

# init global stuff ngay khi start server
init_gemini()
get_embed_model_doctor()
load_index_and_meta_doctor()
init_symptom_pipeline()


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/api/health-agent", methods=["POST"])
def health_agent():
    """
    AI Agent Health Assistant (multi-turn + RAG + MLP + routing)

    Request format:
    {
      "text": "em bị đau thượng vị, ợ chua nhiều",
      "session_id": "optional - nếu không gửi sẽ tạo mới",
      "top_k_diseases": 20,
      "top_k_doctors": 10
    }
    """
    data = request.get_json(force=True, silent=True) or {}

    # --- read user input ---
    user_text = (data.get("text") or "").strip()
    if not user_text:
        return jsonify({"error": "Thiếu 'text' trong request body"}), 400

    top_k_diseases = int(data.get("top_k_diseases") or TOP_K_DISEASES)
    top_k_doctors = int(data.get("top_k_doctors") or 10)

    # --- session handling ---
    session_id = data.get("session_id") or str(uuid.uuid4())

    # lấy history cũ nếu có
    history = consult_sessions.get(session_id, [])

    # lưu input vào history
    history.append({"role": "user", "text": user_text})

    # =========================
    # 1) LLM ROUTER
    # =========================
    router_info = classify_request(user_text)

    triage_info: Optional[Dict] = None
    doctor_info: Optional[Dict] = None

    # =========================
    # 2) TRIỆU CHỨNG (MLP)
    # =========================
    if router_info.get("need_symptom_triage", False):
        triage_info = run_symptom_triage(user_text, top_k=top_k_diseases)

    # =========================
    # 3) DOCTOR FAISS RAG
    # =========================
    if router_info.get("need_doctor_suggestion", False):
        # ưu tiên query từ router, nếu không dùng câu ban đầu
        doctor_query = router_info.get("symptom_brief") or user_text
        doctor_info = run_doctor_suggestion(doctor_query, top_k=top_k_doctors)

    # =========================
    # 4) FINAL LLM RESPONSE (WITH HISTORY)
    # =========================
    try:
        final_answer = generate_final_answer(
            user_text=user_text,
            router_info=router_info,
            triage_info=triage_info,
            doctor_info=doctor_info,
            history=history,
        )
    except Exception as e:
        print("🔥 Lỗi LLM cuối:", e)
        final_answer = (
            "Hệ thống không thể tạo tư vấn đầy đủ cho câu hỏi này. "
            "Bạn nên liên hệ bác sĩ hoặc cơ sở y tế nếu triệu chứng kéo dài."
        )

    # --- lưu assistant reply vào history ---
    history.append({"role": "assistant", "text": final_answer})
    consult_sessions[session_id] = history  # update session memory

    # =========================
    # 5) RETURN JSON API FORMAT
    # =========================
    return jsonify({
        "conversation_id": session_id,
        "question": user_text,
        "answer": final_answer,
        "top_k": top_k_doctors,
        "doctors": doctor_info["doctors"] if doctor_info else []
    })


if __name__ == "__main__":
    # debug=True chỉ dùng local
    app.run(host="0.0.0.0", port=8080, debug=True)
