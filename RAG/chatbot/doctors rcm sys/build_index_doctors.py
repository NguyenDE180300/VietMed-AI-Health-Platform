# build_index_doctors.py

import os
import pandas as pd
import numpy as np
import faiss
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# ============ CONFIG ============

DOCTOR_CSV = "vinmec_doctors_profile.csv"
FAISS_INDEX_PATH = "doctor_index.faiss"
METADATA_PATH = "doctor_metadata.parquet"

EMBED_MODEL_NAME = "bkai-foundation-models/vietnamese-bi-encoder"

# ============ INIT EMBEDDING MODEL ============

_model = None

def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print(f"Đang load embedding model: {EMBED_MODEL_NAME} ...")
        _model = SentenceTransformer(EMBED_MODEL_NAME)
    return _model


def embed_texts_batch(texts: list[str]) -> np.ndarray:
    """
    Embed một batch văn bản bằng SentenceTransformer.
    Trả về np.ndarray shape (batch_size, dim), float32.
    Ở đây mình để normalize=True để dùng cosine (IndexFlatIP).
    """
    model = get_model()
    embs = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=False,  # chuẩn hóa để dùng inner product ~ cosine
    )
    return embs.astype("float32")


# ============ BUILD CHUNK TEXT ============

def build_doctor_chunk(row: pd.Series) -> str:
    parts = []

    name = row.get("name_profile") or row.get("name_list") or ""
    if name:
        parts.append(f"Bác sĩ: {name}")

    hoc_vi = row.get("hoc_vi") or ""
    if hoc_vi:
        parts.append(f"Học vị: {hoc_vi}")

    chuc_vu = row.get("chuc_vu") or ""
    if chuc_vu:
        parts.append(f"Chức vụ: {chuc_vu}")

    chuyen_khoa = row.get("chuyen_khoa") or ""
    if chuyen_khoa:
        parts.append(f"Chuyên khoa: {chuyen_khoa}")

    noi_lam_viec = row.get("noi_lam_viec") or ""
    if noi_lam_viec:
        parts.append(f"Nơi làm việc: {noi_lam_viec}")

    dich_vu = row.get("dich_vu") or ""
    if dich_vu:
        parts.append(f"Dịch vụ: {dich_vu}")

    return "\n".join([str(p) for p in parts if str(p).strip()])


# ============ BUILD INDEX ============

def build_index():
    df = pd.read_csv(DOCTOR_CSV, encoding="utf-8")
    print(f"Đọc được {len(df)} bác sĩ từ {DOCTOR_CSV}")

    df["chunk_text"] = df.apply(build_doctor_chunk, axis=1)
    df = df[df["chunk_text"].str.strip().astype(bool)].reset_index(drop=True)
    print(f"Còn {len(df)} bác sĩ có đủ dữ liệu để embedding.")

    texts = df["chunk_text"].tolist()
    BATCH_SIZE = 64
    all_vecs = []

    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Embedding batches"):
        batch_texts = texts[i:i + BATCH_SIZE]
        vecs_batch = embed_texts_batch(batch_texts)
        all_vecs.append(vecs_batch)

    embeddings = np.vstack(all_vecs)
    print("Embedding shape:", embeddings.shape)

    # FAISS index (Inner Product trên vector đã chuẩn hóa ~ cosine similarity)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    print(f"FAISS index (IP/cosine) chứa {index.ntotal} vector")

    # Lưu index + metadata
    faiss.write_index(index, FAISS_INDEX_PATH)
    df.to_parquet(METADATA_PATH, index=False)

    print(f"Đã lưu index: {FAISS_INDEX_PATH}")
    print(f"Đã lưu metadata: {METADATA_PATH}")
    print("Xong build index bác sĩ!")


if __name__ == "__main__":
    build_index()
