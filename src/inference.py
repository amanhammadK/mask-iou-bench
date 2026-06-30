import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def predict_sentiment(text: str, model_dir: str = "./models/finance_model") -> str:
    """
    Loads the trained model from the specified directory and runs inference on a single string.
    """
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    except Exception as e:
        print(f"Failed to load model from {model_dir}. Please run src/train.py first.")
        return "Unknown"

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    
    with torch.no_grad():
        outputs = model(**inputs)
        
    logits = outputs.logits
    predicted_class = torch.argmax(logits, dim=-1).item()
    
    mapping = {0: "Negative", 1: "Neutral", 2: "Positive"}
    return mapping.get(predicted_class, "Unknown")

if __name__ == "__main__":
    sample_text = "The latest quarterly report shows a massive growth in revenue."
    prediction = predict_sentiment(sample_text)
    print(f"Text: {sample_text}")
    print(f"Predicted Sentiment: {prediction}")
