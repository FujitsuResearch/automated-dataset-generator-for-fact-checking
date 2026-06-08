#!/usr/bin/env python3

import argparse

import compose
import extract

def extract():
    print("Extracting articles...")
    extract.extract_articles()

def compose():
    print("Composing sentences...")
    compose.batch_compose("../data/output.txt")

def main():

    parser = argparse.ArgumentParser()

    # Add an argument to specify the function to run
    parser.add_argument(
        "--m",
        dest="module",
        help="Extract or Compose",
        choices=["extract", "compose"],
        required=True,  # Make the argument required
    )

    args = parser.parse_args()

    # Get the function name from the parsed arguments
    module = args.module

    # Execute the corresponding function based on the function name
    if module == "extract":
        extract()
    elif module == "compose":
        transform()
    else:
        print(f"Error: Invalid function name: {module}")

if __name__ == "__main__":
    main()
    