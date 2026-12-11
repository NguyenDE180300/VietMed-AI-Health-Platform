# VietMed AI Health Platform

**Lung Heroes Team - Devfest 2026**

A collection of Vietnamese health-assistant and chest X-ray analysis
prototypes. The repository combines retrieval-augmented doctor and
symptom-support workflows with a DenseNet-121 chest X-ray classification API.

## Project demo

[![Project demo preview](assets/video_demo_preview.gif)](video_demo.mp4)

The animated preview plays inline; select it to open the full MP4 demo.

## Components

### Vietnamese health assistant

The RAG workflow combines a Vietnamese sentence-embedding model, FAISS doctor
retrieval, BM25 lexical search with reciprocal-rank fusion, an MLP
symptom-to-disease retriever, and Google Gemini for request routing and response
generation. The integrated Flask app in
`RAG/Data/disease symptom/fullapp.py` serves a visual dashboard and exposes:

- `GET /` — symptom and doctor-search dashboard with evidence and score charts.
- `GET /health` — dependency and artifact readiness check.
- `POST /api/health-agent` — multi-turn health-assistant request.
- `POST /api/medication/ocr` — authenticated medication OCR and reminder suggestions.

The request body accepts `text`, an optional `session_id`, and optional
`top_k_diseases` and `top_k_doctors` values. The response includes semantic
symptom matches, uncalibrated model scores, ranked doctor records, and retrieved
source snippets. Related doctor and disease experiments are also kept under
`RAG/chatbot/`.

### Chest X-ray classification

`Xray-prediction/app.py` serves a Flask dashboard and API backed by a
DenseNet-121 model. It displays scores for all 14 findings, supports
class-specific Grad-CAM overlays with an opacity control, and optionally applies
class thresholds loaded from `class_thresholds.json`. The `POST /api/predict`
endpoint accepts an image as multipart form data and returns all class scores
plus a transparent heatmap. Cloudinary upload is optional.

The 14 labels are atelectasis, cardiomegaly, effusion, infiltration, mass,
nodule, pneumonia, pneumothorax, consolidation, edema, emphysema, fibrosis,
pleural thickening, and hernia.

### Medication OCR and reminder suggestions

The health service also exposes `POST /api/medication/ocr`. It accepts a JPEG,
PNG, or WEBP image of a medicine package or prescription, runs local PaddleOCR
Vietnamese recognition, then structures the recognized text into medication
fields and reminder suggestions. Before OCR, the API doubles small images and
applies local luminance-contrast enhancement. Responses include source evidence,
a text recognition confidence summary, explicitly printed clock times only, and a
`requires_user_confirmation` flag.
No dose or schedule is inferred; suggested reminders are returned with
`active: false` so the client must show them for confirmation before saving.

## Repository layout

```text
RAG/
  chatbot/                 Doctor retrieval and disease/symptom experiments
  Data/disease symptom/    Integrated health-agent implementation
  Data/doctors/            Doctor-profile collection scripts
  evaluate_retrieval.py    Recall@k, MRR, and nDCG evaluation
Xray-prediction/
  app.py                   Flask inference API with Grad-CAM
  templates/index.html     Interactive score and heatmap dashboard
  model.pth                DenseNet-121 checkpoint
  requirements.txt         X-ray service dependencies
  evaluate_multilabel.py   Offline patient-level metrics and threshold selection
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

The dashboard is available at `http://localhost:8080/`. The service listens on
port 8080 by default; set the `PORT` environment variable to use another port.
Cloudinary upload is optional, and the transparent heatmap is returned inline.

```text
CLOUDINARY_URL=cloudinary://...
```

When configured, Cloudinary can store the heatmap. Use `CLOUDINARY_URL` or
`CLOUDINARY_CLOUD_NAME`, `CLOUDINARY_API_KEY`, and `CLOUDINARY_API_SECRET`.
Keep credentials in environment variables or a local `.env` file; never commit
them.

The dashboard shows all 14 class scores and lets you select which finding to
visualize. The optional `class_thresholds.json` is intended for thresholds
selected on a patient-level validation set; the default 0.5 thresholds are
uncalibrated.

Evaluate predictions with patient-aligned CSVs containing `patient_id` and one
column per finding:

```bash
python -m pip install -r requirements-eval.txt
python evaluate_multilabel.py \
  --labels validation_labels.csv \
  --scores validation_scores.csv \
  --output-dir evaluation \
  --thresholds-out evaluation/class_thresholds.json
```

The script reports per-class ROC-AUC, average precision, Brier score, 10-bin
expected calibration error, sensitivity/specificity and F1, and produces
diagnostic plots. Review validation-selected thresholds before enabling them
for inference; they are decision thresholds, not clinical cutoffs.

Example request:

```bash
curl -X POST http://localhost:8080/api/predict \
  -F "image=@chest-xray.png"
```

## Health-assistant requirements

The integrated RAG service requires a `GOOGLE_API_KEY` and locally prepared
retrieval/model artifacts, including the doctor FAISS index and metadata and
the symptom model metadata and weights. These artifacts and the source datasets
are not included in this repository. Install the RAG dependencies, including
the tested PaddlePaddle CPU and PaddleOCR versions, from `RAG/requirements.txt`:

```bash
python -m pip install -r RAG/requirements.txt
```

Set `HEALTH_ARTIFACT_DIR` to the directory containing
the artifacts, then run:

```bash
cd "RAG/Data/disease symptom"
python fullapp.py
```

Use the same OIDC bearer token as the health-agent route:

```bash
curl -X POST http://localhost:8080/api/medication/ocr \
  -H "Authorization: Bearer $ACCESS_TOKEN" \
  -F "image=@medicine-label.jpg" \
  -F "language=vi"
```

The response contains `ocr_text`, a `medications` array, and a
`reminder_suggestions` array with medication name, strength, dose, route,
frequency, schedule wording, explicitly printed times, and duration/date fields.
Each extracted field includes supporting OCR text where available. The app
must let the user compare fields with the original image and confirm or correct
them before creating a reminder. The API does not persist uploaded images, but
the recognized text is sent to the configured Gemini service for structuring;
do not upload real patient prescriptions until that data transfer is approved
for your deployment. Responses are marked `Cache-Control: no-store`.
The mean OCR text score is a recognition signal, not confidence that a
medication instruction is medically correct. `/health` reports OCR readiness
and whether PaddlePaddle/PaddleOCR are installed under `features.medication_ocr`.

The dashboard is served at `http://localhost:8080/`. The health endpoint
reports `degraded` until OIDC, the API key, and required artifacts are present.
The `/api/health-agent` endpoint requires an OIDC bearer JWT signed with
RS256/ES256. Configure the trusted issuer and audience; the standard JWKS URL
is derived from the issuer unless `OIDC_JWKS_URL` is set explicitly:

```bash
export OIDC_ISSUER="https://identity.example.com/"
export OIDC_AUDIENCE="vietmed-health-agent"
# Optional when the provider publishes JWKS at a non-standard path:
export OIDC_JWKS_URL="https://identity.example.com/.well-known/jwks.json"
```

The verified token must include `sub`, `iat`, `exp`, and a `roles` array with
one of `patient`, `doctor`, or `admin` (Keycloak `realm_access.roles` is also
accepted). The API never accepts identity or role from request JSON. Conversation
history is namespaced by the verified `sub` and caller-provided session ID, so
two users cannot share history by reusing the same session ID. Obtain tokens
from the configured identity provider; do not mint tokens in this app.

Call the API with the access token issued by that provider:

```bash
curl -X POST http://localhost:8080/api/health-agent \
  -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"text":"I have had a mild headache since this morning."}'
```

The route returns `401` for missing/invalid tokens, `403` for a valid token
without an allowed role, and `503` when OIDC is not configured or the service
artifacts are unavailable. `/health` includes an `oidc_auth` readiness check.
The current static dashboard does not perform OIDC login or attach a bearer
token; use the API example above or connect the dashboard to an OIDC client
before using it with an authenticated deployment.

Agent responses use `Cache-Control: no-store`. LLM error handling avoids
logging raw prompts and provider output. Conversation history is still kept in
a bounded in-memory cache (up to 500 sessions and 12 turns per session), so it
is lost on restart and is not shared between workers. The app currently sends
user-provided text and relevant history to the configured Gemini service; do
not submit real patient data until an approved data-processing setup and
identifier-redaction policy are in place. No shared LLM answer cache is enabled;
this avoids serving one person's personalized health response to another.

### Synthetic data access-control demo

`GET /api/demo/records` demonstrates deny-by-default record visibility over
three synthetic records in `RAG/Data/disease symptom/demo_data/records.json`.
It is separate from `/api/health-agent` and uses its own local demo tokens.
Configure demo bearer tokens locally through `DEMO_ACCESS_TOKENS`; do not put
real tokens or patient information in the repository:

```bash
export DEMO_ACCESS_TOKENS='[
  {"token":"local-patient-token","role":"patient","subject_id":"demo-patient-001"},
  {"token":"local-doctor-token","role":"doctor","subject_id":"doctor-001","assigned_subject_ids":["demo-patient-001","demo-patient-003"]},
  {"token":"local-admin-token","role":"admin","subject_id":"admin-001"}
]'
```

Call the endpoint with `Authorization: Bearer <token>`. Patients can read only
their own synthetic record, doctors only assigned subjects, and admins all
three. Missing/invalid credentials return `401`; an unset token configuration
exposes no records. This is an application-level RBAC/ownership demo, not
production authentication. The main agent route uses the OIDC settings above;
the synthetic-record demo retains its separate local token configuration.

To assess doctor retrieval, create a human-labeled JSONL benchmark with
`ranked_ids` and `relevant_ids` arrays for each query. Use
`RAG/evaluate_retrieval.py` to report Recall@k, MRR, and nDCG@k.

## Important limitations

- This repository contains experiments and API prototypes; it does not provide
  one unified installation or deployment workflow for both components.
- Several RAG scripts are overlapping development versions and expect
  artifacts in their working directory.
- The RAG session cache is in-memory and bounded; it is not shared across
  multiple server workers.
- The disease retriever has no supporting disease-document index yet; its
  ranked suggestions are model outputs, not source-grounded diagnoses.
- X-ray thresholds are uncalibrated defaults until evaluated and reviewed on
  suitable patient-level validation data.
- Predictions and symptom suggestions are not medical diagnoses. They are
  experimental decision-support outputs and must not replace assessment by a
  qualified healthcare professional.
