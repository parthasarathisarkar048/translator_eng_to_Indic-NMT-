# IndicNMT - Neural Machine Translation for Indian Languages

A high-performance **Neural Machine Translation (NMT)** system specifically designed for translating between English and Indian languages (Hindi, Bengali, Tamil) using the **IndicTrans2** transformer architecture.

---

##  Project Overview

This project provides a robust, real-time translation interface powered by a **1 Billion parameter Transformer model** (`IndicTrans2-en-indic`). It handles complex linguistic features of Indian languages, including scripture processing and transliteration edge cases.

##  Key Features

*  **Real-time Translation**: Low-latency inference using FastAPI.
*  **State-of-the-Art Model**: Utilizes AI4Bharat's IndicTrans2 for superior accuracy.
*  **Premium UI**: Modern glassmorphism interface with responsive design.
*  **Built-in Evaluation**: Metrics for BLEU, SacreBLEU, and TER.
*  **Transliteration Support**: Script conversion for Romanized input.
*  **GPU Accelerated**: Automatic CUDA detection for high-speed processing.

---

## System Architecture

```mermaid
graph TD
    UI[Frontend - React/HTML/CSS] -->|POST /translate| BE[FastAPI Backend]
    BE -->|Inference| MODEL[IndicTrans2 Transformer]
    MODEL -->|Decoded Output| BE
    BE -->|JSON Response| UI
    
    subgraph "Core Backend"
        BE
        MODEL
    end
```

---

## Installation & Setup

### 1. Requirements
* Python 3.10 - 3.12 (recommended). Avoid system Python 3.14.
* RAM: 8GB+ (16GB recommended for CPU)
* GPU: 4GB+ VRAM (Optional but recommended)

### 2. Environment Setup
```bash


# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# OR
.\venv\Scripts\activate   # Windows

# Install core dependencies
pip install fastapi uvicorn transformers torch sentencepiece nltk sacrebleu indic-transliteration
```
##  How to Run

### Start the Backend Server
```bash
# Run on port 8013 (matching frontend configuration)
uvicorn app:app --reload --port 8013
```

Windows (recommended):
```powershell
.\run.ps1
```
### Open the Frontend
Simply open `frontend/index.html` in your web browser.

## Supported Translation Paths

| Source  | Target  | Script     | Model                 |
| ------- | ------- | ---------- | --------------------- |
| English | Hindi   | Devanagari | IndicTrans2-en-indic  |
| English | Bengali | Bengali    | IndicTrans2-en-indic  |
| English | Tamil   | Tamil      | IndicTrans2-en-indic  |

### NOTE
## The current version uses the `en-indic` model. For Indic-to-English translation, additional model weights `indic-en` must be downloaded and configured in `model/translator.py`.

## Evaluation & Metrics

The system includes a benchmarking module in `evaluation/metrics.py`. You can calculate accuracy using:
**SacreBLEU**: Industry standard for NMT evaluation.
**TER**: Translation Error Rate.
**NLTK BLEU**: Token-based alignment score.

##  Project Structure
```
.
│app.py              # FastAPI Web Server
│model/
│   └translator.py    # IndicTrans2 Inference Logic
│utils/
│    └transliterate.py # Script conversion utilities
│frontend/
│    └index.html      # Modern UI
│evaluation/
     └metrics.py      # Performance benchmarking

```


## Author
Parth Sarathi Sarkar
