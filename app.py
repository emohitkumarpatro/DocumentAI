import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    pipeline,
    MarianMTModel,
    MarianTokenizer,
)

# 1. LOAD MODELS (this happens once at the start)

print("Loading models (this happens only the first time)...")


# NER model (text -> entities)
ner_pipe = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    grouped_entities=True
)

# Translation model (English -> Hindi)
translation_model_name = "Helsinki-NLP/opus-mt-en-hi"
translation_tokenizer = MarianTokenizer.from_pretrained(translation_model_name)
translation_model = MarianMTModel.from_pretrained(translation_model_name)

print("Models loaded.\n")


from transformers import DonutProcessor, VisionEncoderDecoderModel

print("Loading Donut OCR model...")
donut_processor = DonutProcessor.from_pretrained("naver-clova-ix/donut-base")
donut_model = VisionEncoderDecoderModel.from_pretrained("naver-clova-ix/donut-base")


# 2. OCR FUNCTION

def run_ocr(image_path: str) -> str:
    image = Image.open(image_path).convert("RGB")

    # ✅ Donut task prompt (MANDATORY)
    task_prompt = "<s_docvqa><s_question>extract all text<s_answer>"

    # Encode image
    pixel_values = donut_processor(
        image,
        return_tensors="pt"
    ).pixel_values

    # Encode prompt
    decoder_input_ids = donut_processor.tokenizer(
        task_prompt,
        add_special_tokens=False,
        return_tensors="pt"
    ).input_ids

    with torch.no_grad():
        outputs = donut_model.generate(
            pixel_values,
            decoder_input_ids=decoder_input_ids,
            max_length=1024,
            num_beams=4,
            early_stopping=True
        )

    # Decode output
    text = donut_processor.batch_decode(outputs, skip_special_tokens=True)[0]

    return text.strip()




# 3. SIMPLE DOCUMENT CLASSIFICATION (RULE-BASED FOR NOW)

def classify_document(text: str) -> str:
    """
    Very simple rule-based classifier.
    For a real system, you'd train a transformer classifier here.
    """
    t = text.lower()
    if "invoice" in t or "amount due" in t or "total" in t:
        return "Invoice"
    elif "curriculum vitae" in t or "resume" in t or "experience" in t:
        return "Resume"
    elif "passport" in t:
        return "Passport"
    elif "bill" in t or "payment" in t:
        return "Bill / Payment Document"
    else:
        return "Generic Document"


# 4. ENTITY EXTRACTION (NER)

def extract_entities(text: str):
    print("Extracting named entities...")
    results = ner_pipe(text)

    print("\n--- RAW NER OUTPUT ---")
    print(results)

    entities = {}
    for ent in results:
        label = ent["entity_group"]
        word = ent["word"]
        entities.setdefault(label, []).append(word)

    for label in entities:
        entities[label] = " ".join(entities[label])

    return entities




# 5. TRANSLATION (ENGLISH -> HINDI)

def translate_text(text: str, target_lang: str = "hi") -> str:
    """
    Translate English text to Hindi using MarianMT.
    This model is already trained for en->hi.
    """
    print("Translating text to Hindi...")
    batch = translation_tokenizer([text], return_tensors="pt", truncation=True)
    generated_ids = translation_model.generate(**batch, max_length=512)
    translated = translation_tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    return translated


# 6. MAIN PIPELINE

def run_pipeline(image_path: str):
    # Step 1: OCR
    ocr_text = run_ocr(image_path)
    print("\n=== OCR TEXT ===")
    print(ocr_text)

    # Step 2: Classification
    doc_type = classify_document(ocr_text)
    print("\n=== DOCUMENT TYPE (CLASSIFICATION) ===")
    print(doc_type)

    # Step 3: Entity Extraction
    entities = extract_entities(ocr_text)
    print("\n=== NAMED ENTITIES (NER) ===")
    if not entities:
        print("No clear entities found (try a document with names/places/organizations).")
    else:
        for label, value in entities.items():
            print(f"{label}: {value}")

    # Step 4: Translation
    translated_text = translate_text(ocr_text)
    print("\n=== TRANSLATED TEXT (ENGLISH -> HINDI) ===")
    print(translated_text)


if __name__ == "__main__":
    # Expect: python app.py path/to/image.png
    if len(sys.argv) < 2:
        print("Usage: python app.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    if not Path(image_path).exists():
        print(f"Error: File not found: {image_path}")
        sys.exit(1)

    run_pipeline(image_path)
