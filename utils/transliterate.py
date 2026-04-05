from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

def roman_to_hindi(text):
    return transliterate(text, sanscript.ITRANS, sanscript.DEVANAGARI)