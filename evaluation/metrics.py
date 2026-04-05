import sacrebleu
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import nltk

# Ensure NLTK resources are available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

def calculate_bleu(reference, candidate):
    """
    Calculates BLEU score for a single sentence pair.
    """
    reference_tokens = nltk.word_tokenize(reference)
    candidate_tokens = nltk.word_tokenize(candidate)
    
    # Using smoothing to handle cases with no n-gram matches
    cc = SmoothingFunction()
    score = sentence_bleu([reference_tokens], candidate_tokens, smoothing_function=cc.method1)
    return score * 100

def calculate_sacrebleu(reference, candidate):
    """
    Calculates SacreBLEU score (standard for NMT evaluation).
    """
    # SacreBLEU expects lists of sentences
    bleu = sacrebleu.corpus_bleu([candidate], [[reference]])
    return bleu.score

def calculate_ter(reference, candidate):
    """
    Calculates TER (Translation Error Rate).
    """
    # Simple TER calculation using sacrebleu
    ter = sacrebleu.corpus_ter([candidate], [[reference]])
    return ter.score
