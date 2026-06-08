from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset, Features, Value, ClassLabel
import torch
import requests
from bs4 import BeautifulSoup
import json
import argparse
import time

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

# Core function that does fact-checking on the language model
def fact_check(claim, evidence):

    input_text = f"[CLS] {claim} [SEP] {evidence} [SEP]"  # Adjust format if needed
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, padding=True).to(device)  # Move input to the device

    with torch.no_grad():  # Disable gradient calculation for inference
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1) # Get probabilities
        predicted_class = torch.argmax(probabilities, dim=-1) # Get the predicted class
        predicted_class.to('cpu')  # Move predicted class to CPU for easier handling
        predicted_class_value = predicted_class.item()

    # return prediction
    return  predicted_class_value

# Load and fact-check the FEVER dataset
def evaluate_fever(model, tokenizer):

    features = Features({
        "id": Value("string"),
        "label": ClassLabel(names=["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]),
        "claim": Value("string"),
        "evidence_annotation_id": Value("string"),
        "evidence_id": Value("string"),
        "evidence_wiki_url": Value("string"),
        "evidence_sentence_id": Value("string"),
    })

    # dataset = load_dataset("fever", "v1.0", features=features, trust_remote_code=True, split="train")
    dataset = load_dataset("fever", "v1.0")
    dataset = dataset['paper_test']
    correct = 0
    correct_support = 0
    total_support = 0
    correct_refute = 0
    total_refute = 0
    correct_nei = 0
    total_nei = 0
    total = 0

    # Store all types of estimated answers
    results = [[0 for i in range(3)] for j in range(3)] 

    labels = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]

    for i in range(len(dataset)):
        url = dataset[i]['evidence_wiki_url'].replace('-LRB-', '(').replace('-RRB-', ')')
        wiki_url = f"https://en.wikipedia.org/wiki/{url}"
        header = {"User-Agent": "Fact Checker. <EMAIL_ADDRESS>"}
        response = requests.get(wiki_url, headers=header)
        while response.status_code == 429:
            time.sleep(5)
            response = requests.get(wiki_url, headers=header)
        soup = BeautifulSoup(response.content, 'html.parser')
        content_div = soup.find('div', {'id': 'mw-content-text'})
        intro_paragraphs = []
        for element in content_div.find('div', {'class': 'mw-parser-output'}).children: # Iterate through the children of the parser output div
            if element.name == 'p':
                intro_paragraphs.append(element.get_text(strip=True)) # Extract text and remove whitespace
            elif element.name == 'div' and 'mw-heading' in element.get('class', []):
                break

        intro_text = "\n\n".join(intro_paragraphs)
        # print(intro_text)

        result = fact_check(dataset[i]['claim'], intro_text)

        if (dataset[i]["label"] == "SUPPORTS"):
            total_support += 1
            if result == labels.index(dataset[i]["label"]):
                correct_support += 1
                correct += 1
        if (dataset[i]["label"] == "REFUTES"):
            total_refute += 1
            if result == labels.index(dataset[i]["label"]):
                correct_refute += 1
                correct += 1
        if (dataset[i]["label"] == "NOT ENOUGH INFO"):
            total_nei += 1
            if result == labels.index(dataset[i]["label"]):
                correct_nei += 1
                correct += 1
        total += 1
        results[labels.index(dataset[i]["label"])][result] += 1
        print(f'{dataset[i]["label"]} - {result}')
        print(f"Accuracy: {correct / total * 100:.2f}% ({correct}/{total}). Support: {correct_support}/{total_support}, Refute: {correct_refute}/{total_refute}, NEI: {correct_nei}/{total_nei}. Results: {results}")

def evaluate_rawfc(model, tokenizer):
    
    dataset_file = "data/rawfc_test.jsonl"
    
    correct = 0
    correct_support = 0
    total_support = 0
    correct_refute = 0  
    total_refute = 0
    total = 0

    # Store all types of estimated answers
    results = [[0 for i in range(3)] for j in range(3)] 

    labels = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]

    with open(dataset_file, 'r', encoding='utf-8') as f:
        for line in f:
            sample = json.loads(line.strip())  
            evidence = sample['evidence']
            claim = sample['claim']
            label = sample['label']

            result = fact_check(claim, evidence)
            if (label == "SUPPORTS"):
                total_support += 1
                if result == labels.index(label):
                    correct_support += 1
                    correct += 1
            if (label == "REFUTES"):
                total_refute += 1
                if result == labels.index(label):
                    correct_refute += 1
                    correct += 1
            total += 1
            results[labels.index(label)][result] += 1
            print(f'{label} - {result}')
            print(f"Accuracy: {correct / total * 100:.2f}% ({correct}/{total}). Support: {correct_support}/{total_support}, Refute: {correct_refute}/{total_refute}, NEI: {0}/{0}. Results: {results}")

    # Calculate F1
    f1_scores = []
    for i in range(2):
        tp = results[i][i]
        fp = sum(results[j][i] for j in range(2) if j != i)
        fn = sum(results[i][j] for j in range(2) if j != i)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        f1_scores.append(f1)

    for i, f1 in enumerate(f1_scores):
        print(f"Class {i}: F1: {f1:.4f}")
    avg_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0
    print(f"Average F1: {avg_f1:.4f}")

def evaluate_liarraw(model, tokenizer):
    dataset_file = "data/liarraw_test.jsonl"
    
    correct = 0
    correct_support = 0
    total_support = 0
    correct_refute = 0
    total_refute = 0
    total = 0

    # Store all types of estimated answers
    results = [[0 for i in range(3)] for j in range(3)] 

    labels = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]

    with open(dataset_file, 'r', encoding='utf-8') as f:
        for line in f:
            sample = json.loads(line.strip())  
            evidence = sample['evidence']
            claim = sample['claim']
            label = sample['label']

            result = fact_check(claim, evidence)
            if (label == "SUPPORTS"):
                total_support += 1
                if result == labels.index(label):
                    correct_support += 1
                    correct += 1
            if (label == "REFUTES"):
                total_refute += 1
                if result == labels.index(label):
                    correct_refute += 1
                    correct += 1
            total += 1
            results[labels.index(label)][result] += 1
            print(f'{label} - {result}')
            print(f"Accuracy: {correct / total * 100:.2f}% ({correct}/{total}). Support: {correct_support}/{total_support}, Refute: {correct_refute}/{total_refute}, NEI: {0}/{0}. Results: {results}")

    # Calculate F1
    f1_scores = []
    for i in range(2):
        tp = results[i][i]
        fp = sum(results[j][i] for j in range(2) if j != i)
        fn = sum(results[i][j] for j in range(2) if j != i)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        f1_scores.append(f1)

    for i, f1 in enumerate(f1_scores):
        print(f"Class {i}: F1: {f1:.4f}")
    avg_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0
    print(f"Average F1: {avg_f1:.4f}")

def evaluate_generated(model, dataset_path, tokenizer):

    dataset = dataset_path
    correct = 0
    correct_support = 0
    correct_refute = 0
    correct_nei = 0
    total_support = 0
    total_refute = 0
    total_nei = 0
    total = 0
    iterations = 0
    labels = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"] 
    # Store all types of estimated answers
    results = [[0 for i in range(3)] for j in range(3)] 

    with open(dataset, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            iterations += 1
            sample = json.loads(line.strip())  
            evidence = sample['evidence']
            claim = sample['claim']

            result = fact_check(claim, evidence)

            if (sample["label"] == "SUPPORTS"):
                total_support += 1
                if result == labels.index(sample["label"]):
                    correct_support += 1
                    correct += 1
            if (sample["label"] == "REFUTES"):
                total_refute += 1
                if result == labels.index(sample["label"]):
                    correct_refute += 1
                    correct += 1
            if (sample["label"] == "NOT ENOUGH INFO"):
                total_nei += 1
                if result == labels.index(sample["label"]):
                    correct_nei += 1
                    correct += 1
            total += 1
            results[labels.index(sample["label"])][result] += 1
            print(f'{sample["label"]} - {result}')
            print(f"Accuracy: {correct / total * 100:.2f}% ({correct}/{total}). Support: {correct_support}/{total_support}, Refute: {correct_refute}/{total_refute}, NEI: {correct_nei}/{total_nei}. Results: {results}")

    # Calculate F1
    f1_scores = []
    for i in range(3):
        tp = results[i][i]
        fp = sum(results[j][i] for j in range(3) if j != i)
        fn = sum(results[i][j] for j in range(3) if j != i)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        f1_scores.append(f1)

    for i, f1 in enumerate(f1_scores):
        print(f"Class {i}: F1: {f1:.4f}")
    avg_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0
    print(f"Average F1: {avg_f1:.4f}")

def load_vitaminc():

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
    labels = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"] 

    dataset = load_dataset("tals/vitaminc", features=features, split="test")

    return dataset

def evaluate_vitaminc(model, tokenizer):
    dataset = load_vitaminc()
    correct = 0
    total = 0
    # Store all types of estimated answers
    results = [[0 for i in range(3)] for j in range(3)] 

    labels = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]

    for i in range(len(dataset)):
        claim = dataset[i]['claim']
        evidence = dataset[i]['evidence']
        result = fact_check(claim, evidence)
        print(f'{result} - {dataset[i]["label"]}')
        if (result == dataset[i]["label"]):
            correct += 1
        total += 1
        results[dataset[i]["label"]][result] += 1
        print(f"Accuracy: {correct / total * 100:.2f}% ({correct}/{total}). Results: {results}")
    
    # Calculate F1
    f1_scores = []
    for i in range(3):
        tp = results[i][i]
        fp = sum(results[j][i] for j in range(3) if j != i)
        fn = sum(results[i][j] for j in range(3) if j != i)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        f1_scores.append(f1)

    for i, f1 in enumerate(f1_scores):
        print(f"Class {i}: F1: {f1:.4f}")
    avg_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0
    print(f"Average F1: {avg_f1:.4f}")

def prepare_model(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)

    model.to(device)
    model.eval()  # Set the model to evaluation mode
    return model, tokenizer

if __name__ == "__main__":
    # Use argparse to handle command-line arguments
    argparser = argparse.ArgumentParser()
    argparser.add_argument("model", help="Language model to be evaluated.")
    argparser.add_argument("dataset", help="Dataset to evaluate on.")
    argparser.add_argument("--gen_path", help="Path to the generated dataset")
    args = argparser.parse_args()

    model, tokenizer = prepare_model(args.model)
    if args.dataset == "vitaminc":
        evaluate_vitaminc(model, tokenizer)
    elif args.dataset == "fever":
        evaluate_fever(model, tokenizer)
    elif args.dataset == "rawfc":
        evaluate_rawfc(model, tokenizer)
    elif args.dataset == "liarraw":
        evaluate_liarraw(model, tokenizer)
    elif args.dataset == "gen":
        evaluate_generated(model, args.gen_path, tokenizer)
    else:
        print("Dataset not passed. Either 'vitaminc', 'gen' or 'fever'.")
        exit(1)
        