import argparse
import json
from collections import Counter
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from datasets import load_dataset

# General function to load the dataset and create the data splits
def load_data(dataset_path):

    if dataset_path == "fever":
        dataset = load_dataset("fever", "v1.0")
        dataset = dataset['paper_test']

        data = []
        labels = []
        for sample in dataset:
            data.append(sample['claim'])
            labels.append(sample['label'])

    elif dataset_path == "vitaminc":
        dataset = load_dataset("tals/vitaminc")
        dataset = dataset['test']

        data = []
        labels = []
        for sample in dataset:
            data.append(sample['claim'])
            labels.append(sample['label'])

    else:
        data = []
        labels = []

        with open(dataset_path, 'r') as f:
            for line in f:
                sample = json.loads(line.strip())
                data.append(sample['claim'])
                labels.append(sample['label'])

    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(data)

    X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=51, stratify=labels)

    return X_train, X_test, y_train, y_test

def majority(X_train, X_test, y_train, y_test):
    majority_label = Counter(y_train).most_common(1)[0][0]
    y_pred = [majority_label] * len(y_test)

    print(classification_report(y_test, y_pred, digits=4))

def svm(X_train, X_test, y_train, y_test):
    clf = LinearSVC() # Using LinearSVC because we have a hell of a lot of data and things may be linear
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    print(classification_report(y_test, y_pred, digits=4))

def logistic_regression(X_train, X_test, y_train, y_test):
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    print(classification_report(y_test, y_pred, digits=4))

def naive_bayes(X_train, X_test, y_train, y_test):
    clf = MultinomialNB()
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    print(classification_report(y_test, y_pred, digits=4))

def main():
    argparser = argparse.ArgumentParser()
    argparser.add_argument("baseline", help="Baseline model to evaluate.")
    argparser.add_argument("dataset", help="Dataset.")

    args = argparser.parse_args()

    baseline_functions = {
        "majority": majority,
        "svm": svm,
        "lr": logistic_regression,
        "nb": naive_bayes,
    }

    X_train, X_test, y_train, y_test = load_data(args.dataset)

    if args.baseline == 'all':
        for name, func in baseline_functions.items():
            print(name)
            func(X_train, X_test, y_train, y_test)
    else:
        baseline_function = baseline_functions.get(args.baseline)
        if baseline_function:
            baseline_function(X_train, X_test, y_train, y_test)
        else:
            print("Baseline not found")

if __name__ == "__main__":
    main()
