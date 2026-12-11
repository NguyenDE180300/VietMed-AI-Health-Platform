# VietMed AI Health Platform

A collection of Vietnamese health-assistant and chest X-ray analysis
prototypes. The repository combines retrieval-augmented doctor and
symptom-support workflows with a DenseNet-121 chest X-ray classification API.

## Components

### Vietnamese health assistant

The RAG workflows combine a Vietnamese sentence-embedding model, FAISS doctor
retrieval, an MLP symptom-to-disease retriever, and Google Gemini for request
routing and response generation. The integrated Flask API in
`RAG/Data/disease symptom/fullapp.py` exposes:

- `GET /health` — service health check.
- `POST /api/health-agent` — multi-turn health-assistant request.

The request body accepts `text`, an optional `session_id`, and optional
`top_k_diseases` and `top_k_doctors` values. Related doctor and disease
experiments are also kept under `RAG/chatbot/`.

### Chest X-ray classification

`Xray-prediction/app.py` serves a Flask API backed by a DenseNet-121 model. It
returns the top five predictions from 14 chest X-ray findings and generates a
Grad-CAM visualization for the highest-ranked class. The prediction endpoint
is `POST /api/predict` and accepts an image as multipart form data. Grad-CAM
images are uploaded to Cloudinary.

The 14 labels are atelectasis, cardiomegaly, effusion, infiltration, mass,
nodule, pneumonia, pneumothorax, consolidation, edema, emphysema, fibrosis,
pleural thickening, and hernia.

## Repository layout

```text
RAG/
  chatbot/                 Doctor retrieval and disease/symptom experiments
  Data/disease symptom/    Integrated health-agent implementation
  Data/doctors/           Doctor-profile collection scripts
Xray-prediction/
  app.py                   Flask inference API with Grad-CAM
  model.pth                DenseNet-121 checkpoint
  requirements.txt         X-ray service dependencies
```

## Running the X-ray API

Use Python 3.10. The X-ray service dependencies are listed in
`Xray-prediction/requirements.txt`.

```bash
cd Xray-prediction
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

The service listens on port 8080 by default. Set the `PORT` environment
variable to use another port. Cloudinary credentials are required for the
Grad-CAM upload:

```text
CLOUDINARY_URL=cloudinary://...
```

Alternatively, configure `CLOUDINARY_CLOUD_NAME`, `CLOUDINARY_API_KEY`, and
`CLOUDINARY_API_SECRET`. Keep credentials in environment variables or a local
`.env` file; never commit them.

Example request:

```bash
curl -X POST http://localhost:8080/api/predict \
  -F "image=@chest-xray.png"
```

## Health-assistant requirements

The integrated RAG service requires a `GOOGLE_API_KEY` and locally prepared
retrieval/model artifacts, including the doctor FAISS index and metadata and
the symptom model metadata and weights. These artifacts and the source datasets
are not included in this repository. The RAG code does not have a dedicated
requirements file, so install its dependencies separately, including Flask,
PyTorch, FAISS, pandas, sentence-transformers, python-dotenv, and the Google
Generative AI SDK.

## Important limitations

- This repository contains experiments and API prototypes; it does not provide
  one unified installation or deployment workflow for both components.
- Several RAG scripts are overlapping development versions and expect
  artifacts in their working directory.
- The X-ray endpoint requires Cloudinary configuration to upload its Grad-CAM
  output.
- Predictions and symptom suggestions are not medical diagnoses. They are
  experimental decision-support outputs and must not replace assessment by a
  qualified healthcare professional.
