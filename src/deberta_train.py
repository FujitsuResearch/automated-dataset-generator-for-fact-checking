from datasets import Dataset, DatasetDict, load_dataset, Features, Value, ClassLabel
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, DataCollatorWithPadding
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import torch
import pandas as pd
import argparse
import json
import time
import copy
import random
import numpy as np
import os

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(f"Using device: {device}")

model_name = "microsoft/deberta-v3-base"

tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

def tokenize(items):
    tokenized = tokenizer(items["claim"], items["evidence"], truncation=True, padding="max_length", max_length=512)
    return tokenized

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def split_dataset(input_file, split):
    dataset = []
    item = []
    evidence = ""

    # Loop through the dataframe dataset
    for index, sample in input_file.iterrows():
        if sample['evidence'] != evidence:
            if (len(dataset) == 0) and (len(item) == 0):
                item.append(sample)
                evidence = sample['evidence']
            else:
                dataset.append(copy.deepcopy(item))
                item = []
                evidence = sample['evidence']
                item.append(sample)
        else:
            item.append(sample)

    print(len(dataset))

    #shuffle
    random.seed(51)
    random.shuffle(dataset)

    train_dataset = []
    val_dataset = []
    test_dataset = []

    for i in range(len(dataset)):
        if i < int(len(dataset)*split):
            for sample in dataset[i]:
                train_dataset.append(sample)
        else:
            if i < int(len(dataset)*(split + (1 - split)/2)):
                for sample in dataset[i]:
                    val_dataset.append(sample)
            else:
                for sample in dataset[i]:
                    test_dataset.append(sample)
    

    pd.DataFrame(train_dataset).to_json('data/train.jsonl', orient='records', lines=True, force_ascii=False)
    pd.DataFrame(val_dataset).to_json('data/validation.jsonl', orient='records', lines=True, force_ascii=False)
    pd.DataFrame(test_dataset).to_json('data/test.jsonl', orient='records', lines=True, force_ascii=False)

    return train_dataset, val_dataset, test_dataset

def train_deberta(tokenized_dataset, num_labels, output_dir):

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    print(num_labels)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    model = model.to(device)

    # Define the training arguments
    # Note: batch size 10 for 16GB RAM with 512 tokens
    training_args = TrainingArguments(
        output_dir=output_dir,               # Output directory
        learning_rate=2e-5,                  # Learning rate
        per_device_train_batch_size=12,      # Batch size for training
        per_device_eval_batch_size=12,       # Batch size for evaluation
        num_train_epochs=3,                  # Number of training epochs
        weight_decay=0.01,                   # Weight decay
        warmup_ratio=0.1,
        eval_strategy="epoch",               # Evaluate at the end of each epoch
        save_strategy="epoch",               # Save at the end of each epoch
        load_best_model_at_end=True,         # Load the best model at the end of training
        metric_for_best_model="accuracy",    # Metric to use for selecting the best model
        push_to_hub=False,                   # Set to True to push to Hugging Face Hub
        #hub_model_id="your-model-id",       # Your model ID on Hugging Face Hub
    )

    # Define the Trainer
    trainer = Trainer(
        model=model,                                  # The model to train
        args=training_args,                           # The training arguments
        train_dataset=tokenized_dataset["train"],     # The training dataset
        eval_dataset=tokenized_dataset["validation"], # The evaluation dataset
        data_collator=data_collator,                  # Data collator for batching
        # data_collator=tokenizer,                    # The tokenizer
        compute_metrics=compute_metrics,               # The evaluation metrics
    )

    # Train the model
    trainer.train()

    # Evaluate the model on the test set
    results = trainer.evaluate(tokenized_dataset["test"])
    print(results)

    trainer.save_model(output_dir)

def train_deberta_vitaminc(model_output):
    
    features = Features({
        "unique_id": Value("string"),
        "case_id": Value("string"),
        "wiki_revision_id": Value("string"),
        "label": ClassLabel(names=["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]),
        "claim": Value("string"),
        "evidence": Value("string"),
        "page": Value("string"),
        "revision_type": Value("string"),
        "FEVER_id": Value("string"),
        "big_bench_canary": Value("string"),
    })

    dataset = load_dataset("tals/vitaminc", features=features)

    label_list = dataset["train"].features["label"].names
    num_labels = len(label_list)
    label_to_id = {label: i for i, label in enumerate(label_list)}

    # Rename "unique_id" column to "id"
    dataset = dataset.rename_column("unique_id", "id")

    tokenized_dataset = dataset.map(tokenize,batched=True)

    # Remove the original text columns
    tokenized_dataset = tokenized_dataset.remove_columns(["claim", "evidence"])    # Rename the label column to 'labels' (required by Trainer)
    tokenized_dataset = tokenized_dataset.rename_column("label", "labels")

    tokenized_dataset.set_format("torch")

    train_deberta(tokenized_dataset, num_labels=num_labels, output_dir=model_output)


def train_deberta_fever(dataset_path, model_output):
    
    features = Features({
        "label": ClassLabel(names=["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]),
        "claim": Value("string"),
        "evidence": Value("string"),
    })

    # dataset = load_dataset("fever", "v1.0", features=features, trust_remote_code=True, split="train")
    # dataset = load_dataset("fever", "v1.0")
    dataset_train = pd.read_json(f"{dataset_path}/fever_train.jsonl", lines=True)
    dataset_valid = pd.read_json(f"{dataset_path}/fever_valid.jsonl", lines=True)
    dataset_test = pd.read_json(f"{dataset_path}/fever_test.jsonl", lines=True)

    unique_labels = dataset_train['label'].unique().tolist()
    label_to_id = {label: i for i, label in enumerate(unique_labels)}

    dataset_train['label_id'] = dataset_train['label'].map(label_to_id)
    dataset_valid['label_id'] = dataset_valid['label'].map(label_to_id)
    dataset_test['label_id'] = dataset_test['label'].map(label_to_id)
    train_split = Dataset.from_pandas(pd.DataFrame(dataset_train))
    validation_split = Dataset.from_pandas(pd.DataFrame(dataset_valid))
    test_split = Dataset.from_pandas(pd.DataFrame(dataset_test))

    dataset_dict = DatasetDict({"train": train_split,
                                "validation": validation_split,
                                "test": test_split})

    print(dataset_dict)
    print(dataset_dict['train'][0])
    # label_list = dataset_dict["train"].features["label"].names
    labels = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
    num_labels = len(labels)

    tokenized_dataset = dataset_dict.map(tokenize,batched=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Remove the original text columns
    tokenized_dataset = tokenized_dataset.remove_columns(["claim", "evidence", "label"])
    # Rename the label column to 'labels' (required by Trainer)
    tokenized_dataset = tokenized_dataset.rename_column("label_id", "labels")
    tokenized_dataset.set_format("torch")

    # tokenized_dataset = hf_dataset.map(tokenize,batched=True)
    train_deberta(tokenized_dataset, num_labels=num_labels, output_dir=model_output)

def train_deberta_rawfc(dataset_path, model_output):
    train_dataset = pd.read_json(f"{dataset_path}/rawfc_train.jsonl", lines=True)
    validation_dataset = pd.read_json(f"{dataset_path}/rawfc_valid.jsonl", lines=True)
    test_dataset = pd.read_json(f"{dataset_path}/rawfc_test.jsonl", lines=True)
    # Get number of unique labels
    num_labels = train_dataset['label'].nunique()


    labels = {"SUPPORTS": 0, "REFUTES": 1, "NOT ENOUGH INFO": 2}
    if num_labels == 2:
        labels = {"SUPPORTS": 0, "REFUTES": 1}
    unique_labels = train_dataset['label'].unique().tolist()

    label_to_id = {label: i for i, label in enumerate(unique_labels)}
    id_to_label = {i: label for i, label in enumerate(unique_labels)}

    train_dataset['label_id'] = train_dataset['label'].map(label_to_id)
    validation_dataset['label_id'] = validation_dataset['label'].map(label_to_id)
    test_dataset['label_id'] = test_dataset['label'].map(label_to_id)

    train_split = Dataset.from_pandas(pd.DataFrame(train_dataset))
    validation_split = Dataset.from_pandas(pd.DataFrame(validation_dataset))
    test_split = Dataset.from_pandas(pd.DataFrame(test_dataset))

    dataset_dict = DatasetDict({
        'train': train_split,
        'validation': validation_split,
        'test': test_split
    })

    dataset_dict = dataset_dict.rename_column("unique_id", "id")
    
    tokenized_dataset = dataset_dict.map(tokenize,batched=True)
    tokenized_dataset = tokenized_dataset.remove_columns(["claim", "evidence", "label"])
    
    # Rename the label column to 'labels' (required by Trainer)
    tokenized_dataset = tokenized_dataset.rename_column("label_id", "labels")

    tokenized_dataset.set_format("torch")

    # tokenized_dataset = hf_dataset.map(tokenize,batched=True)
    train_deberta(tokenized_dataset, num_labels=num_labels, output_dir=model_output)

def train_deberta_liarraw(dataset_path, model_output):
    train_dataset = pd.read_json(f"{dataset_path}/liarraw_train.jsonl", lines=True)
    validation_dataset = pd.read_json(f"{dataset_path}/liarraw_valid.jsonl", lines=True)
    test_dataset = pd.read_json(f"{dataset_path}/liarraw_test.jsonl", lines=True)
    num_labels = train_dataset['label'].nunique()

    labels = {"SUPPORTS": 0, "REFUTES": 1, "NOT ENOUGH INFO": 2}
    if num_labels == 2:
        labels = {"SUPPORTS": 0, "REFUTES": 1}
    unique_labels = train_dataset['label'].unique().tolist()

    label_to_id = {label: i for i, label in enumerate(unique_labels)}
    id_to_label = {i: label for i, label in enumerate(unique_labels)}

    train_dataset['label_id'] = train_dataset['label'].map(label_to_id)
    validation_dataset['label_id'] = validation_dataset['label'].map(label_to_id)
    test_dataset['label_id'] = test_dataset['label'].map(label_to_id)

    train_split = Dataset.from_pandas(pd.DataFrame(train_dataset))
    validation_split = Dataset.from_pandas(pd.DataFrame(validation_dataset))
    test_split = Dataset.from_pandas(pd.DataFrame(test_dataset))

    dataset_dict = DatasetDict({
        'train': train_split,
        'validation': validation_split,
        'test': test_split
    })

    dataset_dict = dataset_dict.rename_column("unique_id", "id")

    tokenized_dataset = dataset_dict.map(tokenize,batched=True)

    # Remove the original text columns
    tokenized_dataset = tokenized_dataset.remove_columns(["claim", "evidence", "label"])
    # Rename the label column to 'labels' (required by Trainer)
    tokenized_dataset = tokenized_dataset.rename_column("label_id", "labels")

    tokenized_dataset.set_format("torch")

    # tokenized_dataset = hf_dataset.map(tokenize,batched=True)
    train_deberta(tokenized_dataset, num_labels=num_labels, output_dir=model_output)

def train_deberta_gen(dataset, model_output):
    # Train a DeBERTa model using the generated dataset
    dataset = pd.read_json(dataset, lines=True)

    # Get number of unique labels
    num_labels = dataset['label'].nunique()

    # keep the items that have label SUPPORTS, REFUTES, or NOT ENOUGH INFO
    # dataset = dataset[dataset['label'].isin(['SUPPORTS', 'REFUTES', 'NOT ENOUGH INFO'])]

    labels = {"SUPPORTS": 0, "REFUTES": 1, "NOT ENOUGH INFO": 2}
    if num_labels == 2:
        labels = {"SUPPORTS": 0, "REFUTES": 1}
    unique_labels = dataset['label'].unique().tolist()

    label_to_id = {label: i for i, label in enumerate(unique_labels)}
    id_to_label = {i: label for i, label in enumerate(unique_labels)}

    dataset['label_id'] = dataset['label'].map(label_to_id)

    # Rename "unique_id" column to "id"
    dataset = dataset.rename(columns={"unique_id": "id"})

    train_dataset, validation_dataset, test_dataset = split_dataset(dataset, 0.8)
    train_split = Dataset.from_pandas(pd.DataFrame(train_dataset))
    validation_split = Dataset.from_pandas(pd.DataFrame(validation_dataset))
    test_split = Dataset.from_pandas(pd.DataFrame(test_dataset))

    # Shuffle the training split
    train_split = train_split.shuffle()

    dataset_dict = DatasetDict({
        'train': train_split,
        'validation': validation_split,
        'test': test_split
    })

    tokenized_dataset = dataset_dict.map(tokenize,batched=True)
    tokenized_dataset = tokenized_dataset.remove_columns(["claim", "evidence", "label"])

    tokenized_dataset = tokenized_dataset.rename_column("label_id", "labels")
    tokenized_dataset.set_format("torch")

    # tokenized_dataset = hf_dataset.map(tokenize,batched=True)
    train_deberta(tokenized_dataset, num_labels=num_labels, output_dir=model_output)

if __name__ == "__main__":

    # Use argparse to handle command-line arguments
    argparser = argparse.ArgumentParser()
    # argparser.add_argument("model", help="Langauge model of choice.")
    argparser.add_argument("mode", help="Training dataset.")
    argparser.add_argument("dataset", help="Path to the dataset.")
    argparser.add_argument("model", help="Output path to the trained model.")

    args = argparser.parse_args()

    if args.mode == "vitaminc":
        train_deberta_vitaminc(args.model)
    elif args.mode == "fever":
        train_deberta_fever(args.dataset, args.model)
    elif args.mode == "rawfc":
        train_deberta_rawfc(args.dataset, args.model)
    elif args.mode == "liarraw":
        train_deberta_liarraw(args.dataset, args.model)
    elif args.mode == "gen":
        train_deberta_gen(args.dataset, args.model)
    else:
        print("Dataset not passed. Either 'vitaminc' or 'gen'.")
        exit(1)
        