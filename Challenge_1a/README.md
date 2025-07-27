# 🧠 PDF Structure Extractor — Adobe India Hackathon 2025 (Challenge 1A)

This project is a complete offline solution to extract structured document outlines (title and section hierarchy) from PDF files. It is designed to meet all constraints of Challenge 1A of the Adobe India Hackathon 2025.

---

## 📁 Project Structure

Challenge_1a/
├── process_pdfs.py # Main processing script
├── Dockerfile # Docker build configuration
├── requirements.txt # Python dependencies
├── sample_dataset/
│ ├── pdfs/ # Input PDFs
│ ├── outputs/ # Output JSONs
│ └── schema/
│ └── output_schema.json # Output format schema




---

## 📌 Challenge Constraints

- ⏱️ **Execution Time**: ≤ 10 seconds for 50-page PDFs
- 📦 **Model Size**: ≤ 200MB
- 🚫 **No Internet**: Fully offline at runtime
- 🧠 **CPU Only**: No GPU; up to 8 vCPUs and 16GB RAM
- 🖥️ **Platform**: Must run on Linux (amd64)

---

## 🚀 Features

- ✅ Converts PDFs to images using `pdf2image`
- ✅ YOLOv8-based layout detection (H1, H2, H3)
- ✅ Title identification via visual cues and clustering
- ✅ Fallback OCR using EasyOCR
- ✅ Output structured JSON for each PDF
- ✅ Multiprocessing for fast execution

---

## 🐳 Docker Setup

### 🔧 1. Build Docker Image

```bash
docker build --platform linux/amd64 -t pdf-processor .

Put your PDFs in:
sample_dataset/pdfs/


Run the Processor

docker run --rm \
  -v $(pwd)/sample_dataset/pdfs:/app/sample_dataset/pdfs:ro \
  -v $(pwd)/sample_dataset/outputs:/app/sample_dataset/outputs \
  --network none \
  pdf-processor
