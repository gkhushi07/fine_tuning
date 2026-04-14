from transformers import AutoModelForCausalLM, Trainer, TrainingArguments
from src.load_data import load_data
from src.preprocess import preprocess_function
from config.config import *

dataset = load_data()

tokenized_dataset = dataset.map(preprocess_function, batched = True)

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    save_steps=10,
    logging_steps=10
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"]
)

trainer.train()
trainer.save_model(OUTPUT_DIR)
