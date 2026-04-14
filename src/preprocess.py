from transformers import AutoTokenizer
from config.config import MODEL_NAME, MAX_LENGTH

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

def preprocess_function(examples):
    input_ids = []
    labels = []
    attention_masks = []

    for text in examples["text"]:
        tokenized = tokenizer(
            text,
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length"
        )

        label = tokenized["input_ids"].copy()

        # Find where Assistant starts
        split_text = text.split("Assistant:")
        
        if len(split_text) < 2:
            # If no assistant part, skip masking
            prompt_len = len(label)
        else:
            prompt = split_text[0] + "Assistant:"
            prompt_tokens = tokenizer(
                prompt,
                truncation=True,
                max_length=MAX_LENGTH
            )["input_ids"]

            prompt_len = len(prompt_tokens)

        # Mask everything before Assistant response
        label[:prompt_len] = [-100] * prompt_len

        input_ids.append(tokenized["input_ids"])
        labels.append(label)
        attention_masks.append(tokenized["attention_mask"])

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_masks
    }