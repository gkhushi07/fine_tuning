from transformers import AutoTokenizer, AutoModelForCausalLM
from config.config import MODEL_NAME
model_path = "./models"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(model_path)

def generate_response(input_text):
    # Ensure proper prompt format
    if "Assistant:" not in input_text:
        input_text = input_text.strip() + "\nAssistant:"

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        padding=True
    )

    output = model.generate(
        **inputs,
        max_new_tokens=40,
        do_sample=True,
        temperature=0.6,
        top_p=0.9,
        repetition_penalty=1.5,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id
    )

    decoded = tokenizer.decode(output[0], skip_special_tokens=True)

    # 🧠 Extract ONLY assistant response
    if "Assistant:" in decoded:
        response = decoded.split("Assistant:")[1]

        # Stop if model repeats Assistant again
        if "Assistant:" in response:
            response = response.split("Assistant:")[0]

        # Stop if it starts generating a new user turn
        if "User:" in response:
            response = response.split("User:")[0]

        return response.strip()

    return decoded.strip()