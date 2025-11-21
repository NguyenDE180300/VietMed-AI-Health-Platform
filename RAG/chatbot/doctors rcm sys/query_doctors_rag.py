# doctors_rag_api_flask.py

import os
import uuid
from typing import Dict

import faiss
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from flask import Flask, request, jsonify
import google.generativeai as genai
from sentence_transformers import SentenceTransformer

# ============ CONFIG ============

FAISS_INDEX_PATH = "doctor_index.faiss"
METADATA_PATH = "doctor_metadata.parquet"

EMBED_MODEL_NAME = "bkai-foundation-models/vietnamese-bi-encoder"
CHAT_MODEL = "gemini-flash-latest"

SYSTEM_PROMPT = '''Bạn là trợ lý gợi ý bác sĩ từ hệ thống Vinmec.
Chỉ dựa trên thông tin trong CONTEXT để trả lời.
Hãy gợi ý vài bác sĩ phù hợp nhất, giải thích ngắn gọn lý do, và đưa kèm tên khoa / bệnh viện.
Không bịa thêm bác sĩ không có trong context.
Nếu cuộc hội thoại có nhiều lượt, hãy giữ mạch hội thoại và hiểu câu hỏi mới trong bối cảnh các câu trước.'''


# ============ INIT GEMINI (CHO CHAT) ============

def init_gemini():
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Chưa thấy biến môi trường GOOGLE_API_KEY. Hãy set trong .env")
    genai.configure(api_key=api_key)


# ============ INIT EMBEDDING MODEL (BKAI) ============

_embed_model = None

def get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        print(f"Đang load embedding model: {EMBED_MODEL_NAME} ...")
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


def embed_query(text: str) -> np.ndarray:
    """
    Embed câu hỏi bằng BKAI Vietnamese Bi-Encoder.
    Giữ nguyên L2 nên KHÔNG normalize ở đây.
    Trả về shape (1, dim) float32.
    """
    model = get_embed_model()
    emb = model.encode(text, convert_to_numpy=True, normalize_embeddings=False)
    emb = emb.astype("float32")
    return emb[np.newaxis, :]  # (1, dim)


# ============ COSINE SIMILARITY ============

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype("float32")
    b = b.astype("float32")
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


# ============ LOAD INDEX (CACHE TOÀN CỤC) ============

_index = None
_df = None

def load_index_and_meta():
    global _index, _df
    if _index is None or _df is None:
        print(f"Đang load FAISS index từ: {FAISS_INDEX_PATH}")
        _index = faiss.read_index(FAISS_INDEX_PATH)

        print(f"Đang load metadata từ: {METADATA_PATH}")
        _df = pd.read_parquet(METADATA_PATH)

        print(f"Đã load xong index & metadata. Số bác sĩ: {len(_df)}")
    return _index, _df


# ============ RAG QUERY ============

def search_doctors(query: str, top_k: int = 40):
    index, df = load_index_and_meta()

    q_vec = embed_query(query)  # (1, dim)
    q = q_vec[0]                # (dim,)

    # FAISS search (L2, giữ nguyên như index đã build)
    distances, indices = index.search(q_vec, top_k)

    results = []
    for rank, idx in enumerate(indices[0]):
        if idx < 0 or idx >= len(df):
            continue

        row = df.iloc[idx]

        # Lấy lại embedding bác sĩ từ FAISS để tính cosine
        doc_vec = index.reconstruct(int(idx))
        cos_sim = cosine_similarity(q, doc_vec)

        results.append({
            "rank": rank + 1,
            "distance": float(distances[0][rank]),   # L2 distance (debug)
            "cosine_similarity": cos_sim,            # cosine similarity
            "name": row.get("name_profile") or row.get("name_list"),
            "chuyen_khoa": row.get("chuyen_khoa"),
            "noi_lam_viec": row.get("noi_lam_viec"),
            "url": row.get("url"),
            "chunk_text": row.get("chunk_text"),
        })
    return results


def build_context_from_results(results):
    blocks = []
    for r in results:
        block = [
            f"[Bác sĩ #{r['rank']}]",
            f"Tên: {r.get('name')}",
            f"Chuyên khoa: {r.get('chuyen_khoa')}",
            f"Nơi làm việc: {r.get('noi_lam_viec')}",
            f"URL: {r.get('url')}",
            f"Cosine similarity với câu hỏi: {r.get('cosine_similarity'):.4f}",
            "",
            r.get("chunk_text") or "",
        ]
        blocks.append("\n".join([b for b in block if b is not None and str(b).strip()]))
    return "\n\n====================\n\n".join(blocks)


# ============ QUẢN LÝ SESSION CHAT (MULTI-TURN) ============

chat_sessions: Dict[str, object] = {}

def get_or_create_chat_session(conversation_id: str):
    """
    Mỗi conversation_id tương ứng 1 session chat riêng (multi-turn).
    Bên thứ 3 chỉ cần gửi lại conversation_id để giữ mạch.
    """
    if conversation_id in chat_sessions:
        return chat_sessions[conversation_id]

    model = genai.GenerativeModel(
        model_name=CHAT_MODEL,
        system_instruction=SYSTEM_PROMPT,
    )
    chat = model.start_chat(history=[])
    chat_sessions[conversation_id] = chat
    return chat


def ask_doctor_assistant(chat, user_question: str, top_k: int = 5):
    results = search_doctors(user_question, top_k=top_k)
    if not results:
        msg = (
            "Không tìm được bác sĩ phù hợp trong cơ sở dữ liệu cho câu hỏi này. "
            "Vui lòng mô tả chi tiết hơn triệu chứng hoặc chuyên khoa bạn cần."
        )
        # vẫn gửi message vào chat để giữ mạch hội thoại
        resp = chat.send_message(msg)
        return msg, results

    context = build_context_from_results(results)

    prompt = f"""CONTEXT (các bác sĩ phù hợp nhất với câu hỏi lần này):
{context}

---
CÂU HỎI MỚI CỦA NGƯỜI DÙNG:
{user_question}

Hãy trả lời tiếp tục mạch hội thoại đang có, nhưng CHỈ dựa trên thông tin trong CONTEXT ở trên khi gợi ý bác sĩ.
"""

    try:
        resp = chat.send_message(prompt)
        return resp.text, results
    except Exception as e:
        print(f"Lỗi khi gọi Gemini API: {e}")
        return "Xin lỗi, đã có lỗi xảy ra khi tạo câu trả lời.", results


# ============ FLASK APP ============

app = Flask(__name__)

# khởi tạo mọi thứ ngay khi start server
init_gemini()
get_embed_model()
load_index_and_meta()


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/api/doctor-chat", methods=["POST"])
def doctor_chat():
    """
    Body JSON:
    {
      "question": "em đau dạ dày, nội soi ở đâu?",
      "conversation_id": "tùy chọn, nếu không gửi sẽ tạo mới",
      "top_k": 30  # tùy chọn
    }
    """
    data = request.get_json(force=True, silent=True)
    if data is None:
        raise HTTPException(description="Body phải là JSON", response=400)

    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Thiếu 'question'"}), 400

    top_k = int(data.get("top_k") or 30)
    if top_k <= 0:
        top_k = 30

    conversation_id = data.get("conversation_id") or str(uuid.uuid4())

    # lấy / tạo session tương ứng
    chat = get_or_create_chat_session(conversation_id)

    # gọi RAG + LLM
    answer, results = ask_doctor_assistant(chat, question, top_k=top_k)

    # rút gọn thông tin bác sĩ trả về cho bên thứ 3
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

    return jsonify({
        "conversation_id": conversation_id,
        "question": question,
        "answer": answer,
        "top_k": top_k,
        "doctors": doctors_brief,
    })


if __name__ == "__main__":
    # debug=True chỉ dùng local; deploy thì tắt đi
    app.run(host="0.0.0.0", port=8000, debug=True)

