import os
import json
from typing import Dict, List, Tuple, Set

import numpy as np
import torch
import torch.nn as nn
from dotenv import load_dotenv
import google.generativeai as genai
from sentence_transformers import SentenceTransformer


# ========= CONFIG ==========
META_PATH        = "symptom_meta.json"
MODEL_WEIGHTS    = "symptom_mlp.pt"

SYM_EMB_PATH     = "symptom_vi_embs.npy"
SYM_LIST_PATH    = "symptom_vi_list.json"

EMBED_MODEL_NAME = "bkai-foundation-models/vietnamese-bi-encoder"
CHAT_MODEL       = "gemini-flash-latest"

TOP_K            = 20
SYM_THRESHOLD    = 0.75

# ========= LOAD ENV + CONFIG GEMINI ==========
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    raise RuntimeError("❌ Không tìm thấy GOOGLE_API_KEY trong .env")

genai.configure(api_key=API_KEY)
print("🔑 Đã config Gemini.")


# ========= MODEL DL ==========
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
    """
    MLP retriever: input = vector 0/1 triệu chứng, output = xác suất cho từng bệnh.
    Tên bệnh đều là tiếng Việt (idx2disease).
    """
    def __init__(
        self,
        model_path: str = MODEL_WEIGHTS,
        meta_path: str = META_PATH,
        device: torch.device | None = None,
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
        """
        symptom_dict: {"sốt": 1, "ho": 0, ...} theo symptom_cols.
        Thiếu key -> 0.
        """
        vec = [float(symptom_dict.get(name, 0)) for name in self.symptom_cols]
        x = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)  # (1, D)
        return x.to(self.device)

    def predict_top_k(self, symptom_dict: Dict[str, int], k: int = TOP_K) -> List[Tuple[str, float]]:
        """
        Trả về [(tên_bệnh_tiếng_Việt, xác_suất), ...] sắp xếp giảm dần.
        """
        x = self._vectorize(symptom_dict)
        with torch.no_grad():
            logits = self.model(x)          # (1, C)
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

        k = min(k, len(probs))
        idx_sorted = probs.argsort()[-k:][::-1]

        results: List[Tuple[str, float]] = []
        for idx in idx_sorted:
            disease_vi = self.idx2disease[int(idx)]
            results.append((disease_vi, float(probs[idx])))
        return results


# ========= EMBEDDING TRIỆU CHỨNG ==========
def load_or_build_symptom_embedding() -> tuple[SentenceTransformer, np.ndarray, List[str], List[str]]:
    """
    Load hoặc build:
        - embed_model: SentenceTransformer
        - symptom_embs: np.ndarray [N, D]
        - symptom_list: List[str]  (tên triệu chứng chuẩn, theo thứ tự embedding)
        - symptom_cols: List[str]  (từ meta, nên trùng symptom_list)
    """
    # load meta
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    symptom_cols: List[str] = meta["symptom_cols"]

    print(f"📌 Số triệu chứng (từ meta): {len(symptom_cols)}")

    model = SentenceTransformer(EMBED_MODEL_NAME)

    # cố gắng load embedding có sẵn
    if os.path.exists(SYM_EMB_PATH) and os.path.exists(SYM_LIST_PATH):
        symptom_embs = np.load(SYM_EMB_PATH)
        with open(SYM_LIST_PATH, "r", encoding="utf-8") as f:
            symptom_list = json.load(f)

        if len(symptom_list) != len(symptom_cols):
            print("⚠️ symptom_vi_list.json không khớp meta, sẽ build lại embedding.")
        else:
            print("✅ Đã load embedding triệu chứng từ file.")
            return model, symptom_embs, symptom_list, symptom_cols

    # nếu không có hoặc mismatch -> build lại
    print("🔨 Đang build embedding triệu chứng từ meta...")
    symptom_list = symptom_cols[:]  # copy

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
    """
    symptom_texts: list triệu chứng free-text do LLM trả về
    return: tập tên triệu chứng chuẩn (từ symptom_list) đã match
    """
    if not symptom_texts:
        return set()

    q_embs = embed_model.encode(symptom_texts, normalize_embeddings=True)  # (M, D)
    canon_on: Set[str] = set()

    for q in q_embs:
        sims = symptom_embs @ q         # cosine similarity
        idx = int(sims.argmax())
        best_sim = float(sims[idx])
        if best_sim >= threshold:
            canon_name = symptom_list[idx]
            canon_on.add(canon_name)

    return canon_on


def build_symptom_vector(symptom_cols: List[str], canon_on: Set[str]) -> Dict[str, int]:
    """
    symptom_cols: danh sách triệu chứng chuẩn (meta["symptom_cols"])
    canon_on: tập triệu chứng chuẩn đã match bằng embedding
    return: dict {triệu_chứng_chuẩn: 0/1}
    """
    return {name: (1 if name in canon_on else 0) for name in symptom_cols}


# ========= LLM UTILS ==========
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


# ========= STEP 1: GEMINI EXTRACT TRIỆU CHỨNG (FREE-TEXT) ==========
def extract_symptom_texts_llm(user_text: str) -> List[str]:
    """
    Dùng Gemini để trích ra list triệu chứng free-text:
        {
          "trieu_chung_text": ["ho khan kéo dài", "khó thở", "sốt về chiều", ...]
        }
    Không bắt LLM phải khớp tên cột luôn, để nó nói tự nhiên hơn.
    """
    prompt = f"""
Bạn là hệ thống trích xuất triệu chứng y khoa.

Người dùng mô tả:
\"\"\"{user_text}\"\"\"

Nhiệm vụ:
1. Trích ra các triệu chứng chính mà người dùng đang gặp, dưới dạng cụm từ ngắn, tiếng Việt (ví dụ: "ho khan", "khó thở khi gắng sức", "đau tức ngực", "sốt nhẹ", "đau đầu", ...).
2. Không suy đoán triệu chứng mà người dùng KHÔNG nêu.
3. Trả về đúng JSON với format sau (không thêm text ngoài JSON):

{{
  "trieu_chung_text": [
    "triệu chứng 1",
    "triệu chứng 2",
    ...
  ]
}}

Giới hạn tối đa khoảng 15 triệu chứng. Nếu người dùng mô tả rất ít, có thể trả về 1–3 triệu chứng.
"""

    model = genai.GenerativeModel(CHAT_MODEL)
    resp = model.generate_content(prompt)
    raw = resp.text

    try:
        cleaned = clean_json_from_llm(raw)
        data = json.loads(cleaned)
        tri_list = data.get("trieu_chung_text", [])
        if not isinstance(tri_list, list):
            return []
        # lọc các phần tử không phải string
        tri_list = [str(t).strip() for t in tri_list if isinstance(t, str)]
        return tri_list
    except Exception as e:
        print("⚠️ Lỗi parse JSON triệu chứng từ LLM:", e)
        print("Raw LLM output:", raw)
        return []


# ========= RAG HOOK ==========
def retrieve_docs_for_diseases(disease_names: List[str]) -> Dict[str, List[str]]:
    """
    HOOK cho RAG.

    Input:
        disease_names: danh sách bệnh tiếng Việt (top-K từ retriever)

    Output:
        dict: {tên_bệnh: [snippet_1, snippet_2, ...]}

    Tạm thời để trống (demo), bạn có thể:
        - dùng FAISS / vector DB, embed tên bệnh + mô tả
        - hoặc map sang file markdown / json chứa hướng dẫn, rồi cắt snippet
    """
    # TODO: implement RAG thật ở đây
    return {name: [] for name in disease_names}


# ========= BUILD CONTEXT ==========
def build_context_vi(
    user_text: str,
    symptom_dict: Dict[str, int],
    top_diseases: List[Tuple[str, float]],
    docs_by_disease: Dict[str, List[str]],
) -> str:
    lines: List[str] = []

    lines.append("MÔ TẢ TRIỆU CHỨNG CỦA NGƯỜI DÙNG:")
    lines.append(user_text)
    lines.append("")

    # triệu chứng bật 1
    active = [name for name, v in symptom_dict.items() if v == 1]

    lines.append("Triệu chứng đã nhận diện (chuẩn hoá từ mô tả):")
    if active:
        for name in active:
            lines.append(f" - {name}")
    else:
        lines.append(" - (chưa nhận diện được triệu chứng cụ thể nào)")

    lines.append("")
    lines.append("Các bệnh có khả năng liên quan (theo mô hình học máy, không phải chẩn đoán):")
    for i, (d_name, prob) in enumerate(top_diseases, start=1):
        lines.append(f"{i}. {d_name}  (điểm tương đối: {prob:.3f})")

    # nối thêm snippet RAG nếu có
    has_docs = any(docs_by_disease.get(name) for name, _ in top_diseases)
    if has_docs:
        lines.append("")
        lines.append("Một số thông tin tham khảo về các bệnh ở trên:")
        for d_name, _ in top_diseases:
            snippets = docs_by_disease.get(d_name) or []
            if not snippets:
                continue
            lines.append(f"- {d_name}:")
            for s in snippets[:3]:
                lines.append(f"    + {s}")

    return "\n".join(lines)


# ========= STEP 2: GEMINI REASONING ==========
def generate_advice_llm_vi(
    user_text: str,
    symptom_dict: Dict[str, int],
    top_diseases: List[Tuple[str, float]],
    docs_by_disease: Dict[str, List[str]],
) -> str:
    context = build_context_vi(user_text, symptom_dict, top_diseases, docs_by_disease)

    allowed_diseases = [name for name, _ in top_diseases]
    allowed_str = "\n".join(f"- {d}" for d in allowed_diseases)

    prompt = f"""
Bạn là trợ lý hỗ trợ sàng lọc y khoa (triage assistant) nói tiếng Việt.
Bạn KHÔNG được chẩn đoán chính thức, KHÔNG kê toa thuốc.

Dưới đây là NGỮ CẢNH:

======== NGỮ CẢNH =========
{context}
===========================

Bạn ưu tiên trả lời bệnh theo danh sách BỆNH dưới đây, bạn vẫn có thể trả lời thêm các bệnh khác nếu danh sách bệnh không quá chính xác.
{allowed_str}

QUY TẮC:
- Nếu muốn nói chung chung, có thể dùng các cụm như "một số bệnh hô hấp", nhưng không được nêu tên bệnh ngoài danh sách.
- Nếu các bệnh nhạy cảm, bỏ qua chúng và chỉ tập trung vào các bệnh phổ biến.
- Nếu không có triệu chứng nào cung cấp, hãy yêu cầu người dùng cung cấp thêm chi tiết.
Nhiệm vụ:
1. Phân tích triệu chứng và giải thích 2–5 bệnh (ưu tiên trong DANH SÁCH) có vẻ phù hợp nhất, nêu lý do ngắn gọn.
2. Liệt kê các dấu hiệu nguy hiểm (nếu có) cần đi khám GẤP hoặc đến cấp cứu.
3. Đưa ra gợi ý khi nào nên:
   - đi khám sớm (vài ngày tới),
   - theo dõi thêm tại nhà.
4. Trả lời bằng tiếng Việt, dễ hiểu, có thể dùng bullet point.
5. Luôn kết thúc bằng câu:
   "Đây không phải chẩn đoán y khoa chính thức. Bạn cần gặp bác sĩ nếu triệu chứng kéo dài hoặc nặng lên."
Không được nói về AI, mô hình hay thuật toán trong câu trả lời gửi cho người dùng.
"""

    model = genai.GenerativeModel(CHAT_MODEL)
    resp = model.generate_content(prompt)
    return resp.text.strip()


# ========= MAIN LOOP (CLI DEMO) ==========
def run_consult_loop():
    # load retriever + embedding + metadata
    retriever = DeepDiseaseRetrieverVI()
    embed_model, symptom_embs, symptom_list, symptom_cols = load_or_build_symptom_embedding()

    print("\n🤖 Hệ thống tư vấn triệu chứng (RAG-ready, tiếng Việt) đã sẵn sàng!")
    print(f"- Số triệu chứng: {len(symptom_cols)}")
    print(f"- Ví dụ vài triệu chứng: {symptom_cols[:10]}")
    print("\nNhập mô tả triệu chứng (TIẾNG VIỆT). Gõ 'exit' để thoát.\n")

    while True:
        try:
            user_text = input("Bạn: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Tạm biệt!")
            break

        if user_text.lower() in {"exit", "quit"}:
            print("👋 Tạm biệt!")
            break
        if not user_text:
            continue

        # 1) LLM #1: trích triệu_chứng_text (free-text)
        symptom_texts = extract_symptom_texts_llm(user_text)
        print("\n📎 Triệu chứng free-text từ LLM:")
        for t in symptom_texts:
            print(" -", t)

        # 2) Embedding: map về triệu chứng chuẩn
        canon_on = normalize_symptom_texts_to_canon(
            symptom_texts,
            embed_model=embed_model,
            symptom_embs=symptom_embs,
            symptom_list=symptom_list,
            threshold=SYM_THRESHOLD,
        )

        # 3) Build vector 0/1 theo đúng schema
        symptom_dict = build_symptom_vector(symptom_cols, canon_on)

        # 4) DL retriever: top-K bệnh
        top_diseases = retriever.predict_top_k(symptom_dict, k=TOP_K)

        print("\n📌 Top bệnh (theo mô hình):")
        for i, (name, prob) in enumerate(top_diseases[:10], start=1):
            print(f"{i:2d}. {name}  (score: {prob:.3f})")

        # 5) (HOOK) RAG: lấy docs theo bệnh (hiện đang để trống)
        disease_names = [name for name, _ in top_diseases]
        docs_by_disease = retrieve_docs_for_diseases(disease_names)

        # 6) LLM #2: reasoning + tư vấn
        print("\n⏳ Đang tạo tư vấn từ LLM...\n")
        answer = generate_advice_llm_vi(
            user_text=user_text,
            symptom_dict=symptom_dict,
            top_diseases=top_diseases,
            docs_by_disease=docs_by_disease,
        )

        print("🩺 Trợ lý y khoa:")
        print(answer)
        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    run_consult_loop()
