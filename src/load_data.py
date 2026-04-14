from datasets import load_dataset

def load_data():
    dataset = load_dataset("json", data_files={
        "train": "data/train.json"
    })
    return dataset