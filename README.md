# 🌱 CropEcho 

**Tri-Modal AI Fusion: Satellite Telemetry, Ground Sensors, and Computer Vision for Precision Agronomy.**

CropEcho is an advanced, full-stack agricultural intelligence platform designed to simplify farm analytics, identify risks early, and optimize resources. It integrates modeled/simulated satellite and soil estimates (with optional AgroMonitoring surface soil moisture), a physics-based agronomy engine, computer vision, and a RAG-enabled LLM to provide prototype-level insights.

## 🚀 Core Features

*   **🛰️ Satellite & Soil Telemetry Estimates:** NDVI and soil moisture are modeled/simulated estimates; AgroMonitoring API provides optional surface soil moisture when configured.
*   **🌡️ Thermodynamic Yield Engine:** Replaces standard calendar-based growth tracking with Growing Degree Days (GDD). Predicts wheat yields based on biological age, penalized by live extreme heat or drought conditions via the OpenWeather API.
*   **💧 ESG & Sustainability Tracker:** Calculates Water Use Efficiency (WUE) for Wheat farms to help optimize irrigation and maximize harvest tonnage while minimizing resource waste. Non-Wheat crops display `Pending` (`N/A`).
*   **📸 True Fusion AI Diagnostics:**
    *   **Disease Check:** ResNet-50 powered leaf scanning (Wheat-only; non-Wheat farms return HTTP `422` `unsupported_crop` on `/api/farm/<farm_id>/fusion-scan` and disable upload in the dashboard).
    *   **Grain Quality Check:** YOLOv5 analysis (pinned hub ref `ultralytics/yolov5:915bbf2` with streaming SHA-256 checkpoint verification) for seed counting, quality grading, and impurity identification.
*   **🧠 RAG-Enabled LLM Consultant:** Uses ChromaDB and Groq (`GROQ_MODEL`, default `llama-3.3-70b-versatile`) to cross-reference identified plant diseases and available IoT telemetry against an embedded agricultural knowledge base to generate instant, prototype-level advice marked unvalidated.

## 🛠️ Tech Stack

*   **Backend:** Python 3.11+, Flask, SQLAlchemy, SQLite
*   **AI/ML:** LangChain, Chroma, SentenceTransformers, Groq API, YOLOv5, ResNet-50
*   **APIs:** OpenWeather API, AgroMonitoring API (optional)
*   **Frontend:** HTML5, CSS3, Jinja2, Phosphor Icons

## ⚙️ Local Setup & Installation

**1. Clone the repository**
```bash
git clone https://github.com/Sai-Vishwanath/CropEcho.git
cd CropEcho
```

**2. Create and activate a virtual environment**
```bash
python -m venv venv
```

*   **Windows (PowerShell/CMD):**
    ```bash
    venv\Scripts\activate
    ```
*   **Linux / macOS:**
    ```bash
    source venv/bin/activate
    ```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Configure environment variables**

Create a `.env` file in the project root with the following keys (supply your own values; do not commit `.env`):

```env
GROQ_API_KEY=
AGRO_API_KEY=
SECRET_KEY=
OPENWEATHER_API_KEY=
SENSOR_API_KEY=

# Optional settings
GROQ_MODEL=llama-3.3-70b-versatile
RAG_MIN_SCORE=0.0
SESSION_COOKIE_SECURE=0
FLASK_DEBUG=0
```

*   `SECRET_KEY` is required at startup.
*   `GROQ_API_KEY` is optional at startup (the server starts cleanly without it; RAG calls return `provider_error` if missing).
*   `SENSOR_API_KEY` is required to authenticate `/api/farms/active` and `/api/sensor/upload` (via the `X-Sensor-Token` header) when running `sensor_sim.py`.
*   `GROQ_MODEL` overrides the Groq model used by `rag_engine.py` (defaults to `llama-3.3-70b-versatile`).
*   `RAG_MIN_SCORE` sets the minimum ChromaDB relevance score threshold for retrieved chunks (float, defaults to `0.0`).
*   `SESSION_COOKIE_SECURE=1` enables the `Secure` attribute on session cookies (recommended behind HTTPS; defaults to `0` for local HTTP).
*   `FLASK_DEBUG=1` enables Flask debug mode (defaults to off).

**5. Initialize the database & indexes**

Requires **Python 3.11+**. Before first run (or after schema updates), initialize the SQLite schema, WAL mode, and composite indexes:

```bash
flask init-db
```

**6. Build the offline RAG knowledge base (optional)**

To build `./chroma_db` from PDFs in `knowledge_base/` with an atomic staging swap and `.ready` marker (standalone CLI; never imported or auto-rebuilt by Flask):

```bash
python scripts/build_kb.py
```

**7. Private upload storage**

Uploaded and annotated images for `/disease-check`, `/grain-check`, and `/api/farm/<farm_id>/fusion-scan` are validated and stored per user under `instance/uploads/user_<id>/` (ignored by Git and created automatically at startup).

*   Authentication (`@login_required` / `@api_login_required`) is required on `/disease-check`, `/grain-check`, `/uploads/<filename>`, and `/api/farm/<farm_id>/fusion-scan`.
*   Maximum upload size is **10 MB** (`MAX_CONTENT_LENGTH`); oversized uploads return HTTP `413`.
*   Allowed formats are **PNG, JPG, JPEG, and WEBP** (checked by both file extension and image magic-byte header).
*   Files are served back only to their authenticated owner through `/uploads/<filename>`.

## ▶️ Running the Application

**Start the Flask server**
```bash
python app.py
```

**Optional: Run the IoT sensor simulator** (in a separate terminal while the Flask server is running)
```bash
python sensor_sim.py
```

## 🧪 Running Tests

Run the offline farm-ownership regression tests:
```bash
python tests/farm_ownership/test_access.py
```

Or via `unittest`:
```bash
python -m unittest tests.farm_ownership.test_access -v
```

## ⚠️ Notes & Limitations

*   **Wheat-Only Gating:** Wheat is currently the only supported crop for leaf disease computer-vision scanning, yield estimation, growth-stage GDD tracking, and Water Use Efficiency (WUE). Non-Wheat farms display `Pending` (`N/A`) for WUE, disable the Fusion Scan upload button (`Wheat Only`), and return HTTP `422` (`unsupported_crop`) from `/api/farm/<farm_id>/fusion-scan`.
*   **YOLOv5 Supply-Chain Integrity:** Grain quality inference pins the `torch.hub` ref to `ultralytics/yolov5:915bbf2` and verifies the checkpoint SHA-256 hash in streaming chunks before loading weights (failing closed with `RuntimeError` if missing or mismatched).
*   **Simulated Telemetry:** NDVI and soil moisture are modeled/simulated estimates (AgroMonitoring API provides optional surface soil moisture when configured). `sensor_sim.py` generates synthetic moisture and NDVI values for active farms; it does not read from physical IoT hardware. Displayed NPK values for saved farms are crop baseline estimates.
*   **GDD Sowing Date:** The `Farm` model does not yet store a `sowing_date` column, so GDD growth-stage calculations currently fall back to the default baseline date (`2026-01-15`) pending schema decision.
*   **RAG Retrieval & Structured Statuses:** `rag_engine.py` lazily opens an existing `./chroma_db` vector store (requiring `.ready` or legacy `chroma.sqlite3`) and never auto-rebuilds it if missing or empty. It filters chunks by `RAG_MIN_SCORE` (default `0.0`), passes any detected `disease` and non-null telemetry into both similarity search and the LLM prompt, and returns structured results marked `validated: false` with statuses `success`, `empty_evidence`, `no_store`, `provider_error`, or `vision_error` (returned by `fusion_scan` with HTTP `502` on vision failure without saving a scan record).
*   **Fusion Scan Persistence:** `/api/farm/<farm_id>/fusion-scan` records completed scans in `ScanHistory` in a single atomic commit without creating copied `FieldRecord` telemetry rows. Saved entries store explicit status prefixes (`[success]`, `[empty_evidence]`, `[no_store]`, `[provider_error]`). Legacy unprefixed or unknown-prefix entries display as `Legacy / Unclassified` in the Risk Registry.
*   **AI Advice:** Recommendations generated by the RAG consultant are prototype-level, not agriculturally validated, and should not replace licensed agronomic advice. `rag_engine.py` uses the Groq API (`GROQ_MODEL`, default `llama-3.3-70b-versatile`) for response generation.
