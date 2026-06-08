# Automated Dataset Generator for Fact-Checking (ADG-FC)

This is the repository for the Automated Dataset Generator for Fact-Checking tasks, ADG-FC, containing its source code, LLM prompts, and the material to replicate the experimental results presented in our paper.

![generator](generator.jpg)

## Requirements

- Poetry: Poetry 2.1.3 or newer
- Python 3.12 or newer
- Azure OpenAI (*)

(*) In our experiments, we used GPT-4.1 through the Azure OpenAI service. To use the same setup, simply add your endpoint and API key in our environment variables. Nonetheless, as ADG-FC is model agnostic, you can use any open or closed LLM of your choice. In that case, modify `src/llm_api.py` accordingly.

## Installation

Simply clone this repository and install the dependencies using Poetry.

   ```bash
   cd /path/to/work
   git clone https://github.com/FujitsuResearch/automated-dataset-generator-for-fact-checking
   cd automated-dataset-generator-for-fact-checking
   poetry install
   ```

## Execution

ADG-FC is composed of 3 steps: Collect articles from a data source, extract the additional information from the articles (main topic and entities), and sentence generation.

###  Collect data

In our experiments, to generate datasets using Wikinews as source, we generated datasets using a [Wikinews database dump](https://dumps.wikimedia.org/backup-index.html). 

For the ASONAM paper, we used the dump of June 1st, 2025. However, as the dumps are periodically updated (and the dump we used is no longer available), the source code in this repository gathers the latest available dump.

To extract the articles from the dump and save it to a folder `<folder>`, run the following command:

```bash
poetry run python src/extract.py <folder>
```

This will output a file `<folder>/output.txt` containing all the articles from the Wikinews dump. Naturally, some articles may be incomplete, incorrect or irrelevant to the dataset. However, since the volume of data is large, we do not attempt any filtering at this stage, and consider those articles as noise. Additionally, since ADG-FC is meant to be suitable for any data source, specific filtering for Wikinews is not considered to be part of the scope of our work.

###  Generate dataset

Here, we use the collected articles from the previous step, extract the main topic and entities from each article, and generate the dataset.

As mentioned in the Requirements section, if you are using Azure OpenAI, set the following environment variables with your endpoint and API key:
```
export AZURE_OPENAI_ENDPOINT="https://<YOUR-RESOURCE-NAME>.openai.azure.com/"
export AZURE_OPENAI_KEY="<YOUR_AZUREOPENAI_API_KEY>"
```

For information regarding switching between AzureOpen and AzureAI endpoints, refer to the [official documentation](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/switching-endpoints).

For other LLMs or providers, modify the file `src/llm_api.py` according to the LLM or service being used.

#### Generate the entire dataset

To generate the entire dataset from the extracted files, run the following command:

```bash
poetry run python src/compose.py <folder>
```

This will gather the articles from `<folder>/output.txt` and create the dataset files `<folder>/sentences.jsonl` and `<folder>/sentences_clean.jsonl`.
- `sentences.jsonl`: The full dataset including the extracted main topic and entities
- `sentences_clean.jsonl`: The dataset that only includes `id`, `evidence`, `claim`, and `label`.

To speed up this process, we split it into 4 parallel processes. As such, it creates temporary files `<folder>/chunk_*.jsonl`, that are merged and cleaned up at the end of the execution. Depending on the API used, you may run into rate limit issues. A timeout strategy has been implemented, but feel free to modify it in `src/llm_api.py` as needed.

In our implementation, we limit the number of characters of the evidences to 1000 characters to avoid exceeding token limits of common Small Language Models (512 tokens), by truncating the evidence at a paragraph level.

Additionally, note that we have decided to skip articles that trigger the LLM's guardrails. Although it is possible to jailbreak the LLM to bypass this limitation, the volume of data from Wikinews is large enough that we can afford to skip those articles without significantly impacting the dataset size and quality. Feel free to modify the LLM prompts in `src/prompts.py` as needed.

#### Generate specific samples

To generate text for a specific sample with a given ID from the extracted samples, run the following command:

```bash
poetry run python src/compose.py <folder> -id <sample_id>
```

For testing purposes, you can use the file `sample/output.txt` that contains sample data for testing.

### Evaluation

To allow practitioners to replicate the experiments done in our paper, we also provide the source code files for the classification of the dataset using baseline models, as well as the language model fine-tuning and evaluation.

#### Fine-tuning a language model

To fine-tune the language model (DeBERTa-v3-base), run the following command:

```bash
poetry run python src/deberta_train.py <dataset> <dataset_path> <model_name>
```

Where:
- `<dataset>` is the name of the dataset (`vitaminc`, `fever`, `liarraw`, `rawfc`, `gen` (The dataset generated by ADG-FC))
- `<dataset_path>` is the path to the dataset file (e.g., `<folder>/sentences_clean.jsonl`)
- `<model_name>` is the name of the directory in which the fine-tuned model will be saved to (e.g., `models/deberta-gen`).

    Note: 
    - VitaminC is loaded from Hugging Face.
    - FEVER, LIAR-RAW and RAW-FC are loaded from local files. They are passed via the `<dataset_path>` argument, such as `<dataset_path>/fever_train.jsonl`, `<dataset_path>/fever_valid.jsonl`, and `<dataset_path>/fever_test.jsonl` for FEVER. As such, download the desired dataset from their source and save them to the `<dataset_path>` folder.
        - [FEVER](https://fever.ai/dataset/fever.html)
        - [LIAR-RAW and RAW-FC](https://aclanthology.org/2025.emnlp-industry.167.pdf)

#### Evaluating the fine-tuned language model
To evaluate the fine-tuned language model, run the following command:

```bash
poetry run python src/deberta_eval.py <model_name> <eval_dataset>
```

Where:
- `<model_name>` is the name of the directory in which the fine-tuned model is saved (e.g., `models/deberta-gen`).
- `<eval_dataset>` is the path to the evaluation dataset file (`vitaminc`, `fever`, `liarraw`, `rawfc`, or `gen`).
- To evaluate a model on a generated dataset, also pass its path as `--gen_path <dataset_path>`.

    Note: 
    - To evaluate a model with LIAR-RAW and RAW-FC, you will need to download the datasets from their source.
    - To evaluate FEVER, you will also need access to the Wikipedia API.


## How to Cite

If you found this work useful, please consider citing our paper:

```
<To be added upon acceptance and publication>
```