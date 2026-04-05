from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

try:
    MODEL_NAME = "ai4bharat/indictrans2-en-indic-1B"
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, trust_remote_code=True)
    print("Model loaded successfully!")
    
    text = "Hello, how are you?"
    inputs = tokenizer(text, return_tensors="pt", padding=True)
    outputs = model.generate(**inputs, max_length=100)
    translation = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Input: {text}")
    print(f"Translation: {translation}")
except Exception as e:
    print(f"Error: {e}")
