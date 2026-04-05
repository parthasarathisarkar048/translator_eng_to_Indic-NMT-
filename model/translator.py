from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import threading

# For IndicTrans2, we need specify source and target language tags
# The current model 'ai4bharat/indictrans2-en-indic-1B' supports English -> Indic
MODEL_NAME = "ai4bharat/indictrans2-en-indic-1B"

# Mapping from our simple codes to IndicTrans2 language tags
LANG_MAP = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "bn": "ben_Beng",
    "ta": "tam_Taml"
}

_device = "cuda" if torch.cuda.is_available() else "cpu"
_tokenizer = None
_model = None
_load_error = None
_load_lock = threading.Lock()
_is_loading = False


def _load_model():
    global _tokenizer, _model, _load_error
    if _load_error is not None:
        raise RuntimeError(_load_error)
    if _tokenizer is not None and _model is not None:
        return _tokenizer, _model

    with _load_lock:
        if _tokenizer is not None and _model is not None:
            return _tokenizer, _model

        global _is_loading
        _is_loading = True
        try:
            _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
            dtype = torch.float16 if _device == "cuda" else None
            _model = AutoModelForSeq2SeqLM.from_pretrained(
                MODEL_NAME,
                trust_remote_code=True,
                torch_dtype=dtype
            ).to(_device)
            _model.eval()
            return _tokenizer, _model
        except Exception as exc:
            _load_error = (
                "Failed to load the translation model. "
                "Make sure you are running inside the venv and have internet access "
                "for the first download. Original error: "
                f"{exc}"
            )
            raise RuntimeError(_load_error)
        finally:
            _is_loading = False


def is_ready():
    return _tokenizer is not None and _model is not None


def start_background_load():
    if is_ready() or _load_error is not None:
        return

    def _bg():
        try:
            _load_model()
        except Exception:
            pass

    thread = threading.Thread(target=_bg, daemon=True)
    thread.start()

def translate_text(text, source_lang="en", target_lang="hi"):
    """
    Translates text from source_lang to target_lang.
    Note: Current model only supports English -> Indian languages.
    """
    if source_lang not in LANG_MAP or target_lang not in LANG_MAP:
        return f"Error: Unsupported language pair {source_lang} -> {target_lang}"

    src_lang_tag = LANG_MAP[source_lang]
    tgt_lang_tag = LANG_MAP[target_lang]

    # Prepend language pair tag for the model
    # IndicTrans2 expects input in a specific format if not using the official IndicProcessor
    # Simple way: just prepend the source tag, but usually the tokenizer handles it if configured
    
    # Correct usage for IndicTrans2:
    # 1. Input: <src_lang> <text>
    # 2. forced_bos_token_id: tokenizer.convert_tokens_to_ids(tgt_lang_tag)
    
    tokenizer, model = _load_model()
    inputs = tokenizer(text, return_tensors="pt", padding=True).to(_device)
    
    # Get the token ID for the target language
    try:
        tgt_lang_id = tokenizer.convert_tokens_to_ids(tgt_lang_tag)
    except:
        return f"Error: Language tag {tgt_lang_tag} not found in tokenizer"

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_length=256,
            forced_bos_token_id=tgt_lang_id
        )
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)
