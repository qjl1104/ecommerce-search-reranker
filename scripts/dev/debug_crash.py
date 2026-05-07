import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_name = "Alibaba-NLP/gte-multilingual-reranker-base"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(model_name, trust_remote_code=True)

encoding = tokenizer(
    "test query",
    "test title",
    return_tensors="pt"
)

input_ids = encoding["input_ids"]
attention_mask = encoding["attention_mask"]

# Try with explicit position_ids
position_ids = torch.arange(input_ids.shape[1], dtype=torch.long).unsqueeze(0)

# Try with explicit token_type_ids
token_type_ids = torch.zeros_like(input_ids)

try:
    print("Testing forward with just input_ids and attention_mask...")
    model(input_ids=input_ids, attention_mask=attention_mask)
    print("Success 1!")
except Exception as e:
    print("Failed 1:", e)

try:
    print("Testing forward with token_type_ids...")
    model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
    print("Success 2!")
except Exception as e:
    print("Failed 2:", type(e).__name__)

try:
    print("Testing forward with position_ids...")
    model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
    print("Success 3!")
except Exception as e:
    print("Failed 3:", type(e).__name__)

try:
    print("Testing forward with both...")
    model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids, position_ids=position_ids)
    print("Success 4!")
except Exception as e:
    print("Failed 4:", type(e).__name__)
