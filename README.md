# Adobe PDF Extractor — Adobe India Hackathon 2025

This repository contains solutions for **Challenge 1A** and **Challenge 1B** of the Adobe India Hackathon 2025, focused on offline PDF layout analysis, structured outline extraction, and persona-driven document retrieval/ranking.

## Repository Structure

```text
Adobe_PDF_Extractor/
├── Challenge_1a/                   # Challenge 1A: PDF structure & outline extraction
│   ├── process_pdfs.py             # Main multiprocessing extraction pipeline
│   ├── App.py                      # Alternate copy of the extraction script
│   ├── Dockerfile                  # Linux/amd64 container configuration (Python 3.10)
│   ├── requirements.txt            # Python dependencies
│   ├── models/                     # Local cache for YOLO, EasyOCR, and GGUF weights
│   ├── sample_dataset/
│   │   ├── pdfs/                   # Input PDFs
│   │   ├── outputs/                # Generated outline JSONs
│   │   └── schema/                 # Output schema directory
│   └── README.md
└── Challenge_1b/                   # Challenge 1B: Content extraction & RAG ranking
    ├── process_pdf.py              # Hierarchical section/subsection extractor (input/ -> output/)
    ├── extract3.py                 # Flattened section-header/content extractor (input/ -> output/)
    ├── app.py                      # ChromaDB + Cross-Encoder + Ollama RAG pipeline
    ├── App2.py                     # ChromaDB + TinyLlama (llama.cpp) persona-based ranker
    ├── jsons/                      # Pre-extracted South of France sample JSONs
    ├── input/                      # Input PDFs directory
    ├── output/                     # Extracted JSON output directory
    ├── demo-rag-chroma/            # Persistent ChromaDB storage
    ├── models/                     # Local model cache (YOLO-DocLayNet)
    ├── requirements/
    │   ├── requirements.txt        # Runtime dependencies
    │   └── requirements-dev.txt    # Dev dependencies (ruff)
    ├── Makefile                    # Setup, run, lint, and clean helpers
    └── README.md
```

---

## Challenge 1A — PDF Structure Extractor

An offline, CPU-only pipeline that parses PDFs and extracts document titles and hierarchical headings (`H1`, `H2`, `H3`) as JSON.

### How It Works (`Challenge_1a/process_pdfs.py`)

1. **PDF Rendering**: Converts each page to an image using **PyMuPDF (`fitz`)** at 100 DPI.
2. **Layout Detection**: Runs **`yolov11n-doclaynet.pt`** (`hantian/yolo-doclaynet`, cached in `./models`) via `ultralytics` across up to 4 CPU worker processes (`NUM_WORKERS = min(cpu_count(), 4)`).
3. **Text Extraction & OCR Fallback**: Maps detected bounding boxes (`Title`, `Section-header`, `Text`) back to PDF coordinates to extract embedded text via PyMuPDF, falling back to **EasyOCR** (English, CPU) when a region has no embedded text.
4. **Title & Hierarchy Detection**:
   - Scores candidate `Title` blocks using size, confidence, horizontal centering, and vertical position (with fallback to the first `Section-header` or text block on page 0).
   - Clusters `Section-header` blocks with `StandardScaler` + `KMeans` (`n_clusters <= 3`) sorted by mean bounding-box height to assign `H1`–`H3` levels.

### Output Format

Each PDF in `sample_dataset/pdfs/` produces a matching JSON file in `sample_dataset/outputs/`:

```json
{
  "title": "Introduction",
  "outline": [
    {
      "level": "H3",
      "text": "Coastal Adventures",
      "page": 1
    },
    {
      "level": "H2",
      "text": "Beach Hopping",
      "page": 1
    }
  ]
}
```

*(Note: `page` indices are 0-based.)*

### Running with Docker

From `Challenge_1a/`:

```bash
docker build --platform linux/amd64 -t pdf-processor .

docker run --rm \
  -v $(pwd)/sample_dataset/pdfs:/app/sample_dataset/pdfs:ro \
  -v $(pwd)/sample_dataset/outputs:/app/sample_dataset/outputs \
  --network none \
  pdf-processor
```

### Running Locally

```bash
cd Challenge_1a
pip install -r requirements.txt
python process_pdfs.py
```

Logs are written to `Challenge_1a/processing.log`.

> **Note:** On first run, `process_pdfs.py` downloads `yolov11n-doclaynet.pt` from Hugging Face into `./models`. Keep `./models` populated before running offline or with `--network none`.

---

## Challenge 1B — Section Extraction & Persona-Based RAG Ranking

Extracts full section content from PDF collections and ranks the most relevant sections/excerpts for a given user persona and job-to-be-done using local embeddings and LLMs.

### Components

| Script | Purpose | Input | Output |
| --- | --- | --- | --- |
| `process_pdf.py` | Extracts hierarchical outlines (`{"outline": [{"heading", "page", "subsections": [{"text", "page"}]}]}`) using YOLO-DocLayNet + PyMuPDF | `input/*.pdf` | `output/*.json` |
| `extract3.py` | Extracts flattened section content (`[{"section-header", "content"}]`) using YOLO-DocLayNet + PyMuPDF (matches `jsons/*.json`) | `input/*.pdf` | `output/*.json` |
| `app.py` | Indexes JSON chunks into ChromaDB (`nomic-embed-text:latest` via Ollama), re-ranks with `cross-encoder/ms-marco-MiniLM-L-6-v2`, and queries `tinyllama:chat` via Ollama | `jsons/*.json` | Console stream |
| `App2.py` | Indexes flattened section JSONs into ChromaDB (`nomic-embed-text:latest` via Ollama) and prompts local **TinyLlama-1.1B-Chat-v1.0 GGUF** (`llama_cpp`) for top 5 sections and verbatim excerpts | `output/*.json` | `top_chunks.json`, `output_phase3.json` |

### Prerequisites

- Python 3.11+ (with SQLite > 3.35 for ChromaDB)
- [Ollama](https://ollama.com/) running locally on `http://localhost:11434` with the required models pulled:
  ```bash
  ollama pull nomic-embed-text
  ollama pull tinyllama:chat
  ```
- Additional packages used by specific scripts (not all are listed in `Challenge_1b/requirements/requirements.txt`):
  - `process_pdf.py` / `extract3.py`: `ultralytics`, `huggingface-hub`, `opencv-python`, `pillow`, `numpy`
  - `App2.py`: `llama-cpp-python`, `huggingface-hub`

### Setup & Usage

From `Challenge_1b/`:

```bash
# Create .venv and install listed dependencies
make setup
source .venv/bin/activate

# Lint / auto-fix with Ruff
make check
make fix

# Run layout extraction on PDFs placed in Challenge_1b/input/
python process_pdf.py   # hierarchical outline JSONs -> output/
python extract3.py      # flattened section-header/content JSONs -> output/

# Run persona-based ranking (App2.py reads flattened JSONs from output/)
python App2.py
```

*(Note: `make run` executes `streamlit run app.py`, though the Streamlit UI blocks in `app.py` are currently commented out in favor of a CLI flow.)*

---

## Known Notes

- `Challenge_1a/README.md` mentions `pdf2image` and YOLOv8, whereas the actual code uses PyMuPDF (`fitz`) and `yolov11n-doclaynet.pt`.
- `Challenge_1b/app.py` expects JSONs shaped as `{"outline": [{"heading", "page", "subsections": [{"text", "page"}]}]}` (as produced by `process_pdf.py`), whereas the sample files currently in `Challenge_1b/jsons/` use the flattened `[{"section-header", "content"}]` schema produced by `extract3.py`.
