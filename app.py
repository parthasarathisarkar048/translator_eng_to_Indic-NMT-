from fastapi import FastAPI
from pydantic import BaseModel
from model.translator import translate_text, LANG_MAP, is_ready, start_background_load
from utils.transliterate import roman_to_hindi
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Enable CORS for frontend interaction
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SUPPORTED_LANGS = list(LANG_MAP.keys())

class Request(BaseModel):
    text: str
    source_lang: str
    target_lang: str

@app.on_event("startup")
def warm_start_model():
    # Start model download/load in the background so the first request doesn't hang
    start_background_load()

@app.get("/")
def home():
    return {"message": "NMT API is running!"}

@app.post("/translate")
def translate(req: Request):
    if not is_ready():
        return {"error": "Model is still loading (first download can take several minutes). Please try again shortly."}
    # Edge Case 1: Empty input
    if not req.text.strip():
        return {"error": "Empty input"}

    # Edge Case 2: Unsupported language
    if req.source_lang not in SUPPORTED_LANGS or req.target_lang not in SUPPORTED_LANGS:
        return {"error": f"Unsupported language pair {req.source_lang} -> {req.target_lang}"}

    text = req.text

    # Note: ai4bharat/indictrans2-en-indic-1B specifically translates English -> Indic.
    # If the user provides Roman Hindi ("Namaste") and selects En -> Hi, 
    # we can transliterate first or let the model handle it if it understands Romanized Hindi. 
    # Usually, for NMT, we want to translate. 
    
    # Optional logic: If source is 'en' and target is 'hi', and user *meant* transliteration, 
    # though usually translation is preferred.
    # Keep transliteration separately as a 'transliterate' endpoint or if the user specifically chooses it.
    
    try:
        # Pass both languages to the translation function
        translated = translate_text(text, req.source_lang, req.target_lang)
        return {"translated_text": translated}

    except Exception as e:
        return {"error": str(e)}

@app.post("/transliterate")
def transliterate_endpoint(req: Request):
    # Separate endpoint for transliteration
    if req.source_lang == "en" and req.target_lang == "hi":
        return {"transliterated_text": roman_to_hindi(req.text)}
    return {"error": "Transliteration only supported for English to Hindi script"}
