import pandas as pd
import multiprocessing
import json
import argparse
import os
import functools
import time
import copy

import llm_api
import prompts

# LLM parameters
temperature = 0 # A value between 0 and 2, the higher the more random, default is 1
seed = 41 # Let's set a fixed seed for more consistent and replicable results

# ID;Title;Date;Link;Categories;Text;Context;Support;Refute;NEI;Unclaim
def get_context(file,id):
    df = pd.read_csv(file, sep=";", escapechar='\\', dtype={'Date': str})

    article = df.iloc[id]['Text']

    message = prompts.get_prompt('Extract')
    message += article

    response = llm_api.request(temperature, seed, message)

    df.at[id,'Context'] = response

    df.to_csv(file, index=False, sep=";")

def make_sentences(file, id, type):
    df = pd.read_csv(file, sep=";", escapechar='\\', dtype={'Date': str})

    context = df.iloc[id]['Context']
    article = df.iloc[id]['Text']
    date = df.iloc[id]['Date']
    prompt = prompts.get_prompt(type)

    # Build prompt
    request = f'{prompt} {context} Date: {date}. Main Text: {article}'

    response = llm_api.request(temperature, seed, request)

    df.at[id,type]=response
    df.to_csv(file, index=False, sep=";")

def build_sentences(data, folder):

    with open(f'{folder}/chunk_{data.index[0]}.jsonl', 'w', encoding='utf-8') as f:
        pass

    sample = {
            "Unique_ID": 0,
            "Source_ID": 0,
            "Title": "", 
            "Date": "", 
            "Source": "", 
            "Categories": "", 
            "Text": "", 
            "Label": "",
            "Sentence": "",
            "Context": ""
        }
    
    generated_counter = data.index[0] # Counts the number of samples created so far, serves as ID

    # Some statistics
    generated_stats = [0 for i in range(6)]

    # Loop through each row in the DataFrame
    for i in range(0, len(data)):
        start_time = time.time()
        index = data.index[i]
        if not pd.isna(data.iloc[i]['Text']):
            article = data.iloc[i]['Text'] 
            if len(article) > 1000:
                article = shorten_text(text=article, max_length=1000)

        else:
            continue
        date = data.iloc[i]['Date']
    
        batch = []

        # Filter non-news articles
        # prompt = prompts.get_prompt('news_only')
        # prompt += article
        # is_news = llm_api.request(temperature, seed, prompt)
        # if is_news == 0: 
        #     print("Not a news article. Skipping...")
        #     continue

        # Create Sentences
        prompt = prompts.get_prompt('Extract')
        prompt += article
        # print(prompt)

        # # Extract main topic and entities
        context = llm_api.request(temperature, seed, prompt)
        if context == 0: continue

        # # Make sentences
        # True
        # print("Making supporting sentences")
        prompt = prompts.get_prompt('Support')
        prompt += f' \n\n{context} \n\nDate: {date}. \n\nMain Text: {article}'
        support = llm_api.request(temperature, seed, prompt)
        if support == 0: continue

        # False
        # print("Making refuting sentences")
        prompt = prompts.get_prompt('Refute')
        prompt += f' \n\n{context} \n\nDate: {date}. \n\nMain Text: {article}'
        refute = llm_api.request(temperature, seed, prompt)
        if refute == 0: continue

        # NEI
        # print("Making NEI sentences")
        prompt = prompts.get_prompt('NEI')
        prompt += f' \n\n{context} \n\nDate: {date}. \n\nMain Text: {article}'
        nei = llm_api.request(temperature, seed, prompt)
        if nei == 0: continue

        # create one item per line here
        # Support
        for j in range(len(support)):
            sample['Unique_ID'] = 0
            sample['Source_ID'] = index
            sample['Title'] = data.iloc[i]['Title']
            sample['Date'] = None if pd.isna(data.iloc[i]['Date']) else data.iloc[i]['Date']
            sample['Source'] = data.iloc[i]['Source']
            # if data has a colmun "Categories":
            if 'Categories' in data.columns and not pd.isna(data.iloc[i]['Categories']):
                sample['Categories'] = data.iloc[i]['Categories']
            sample['Text'] = article
            sample['Label'] = 'SUPPORTS'
            sample['Sentence'] = support[j]
            sample['Context'] = context

            # Adds a hard copy of the sample to the batch
            batch += [copy.deepcopy(sample)]

            generated_counter += 1

        # Refute
        for j in range(len(refute)):
            sample['Unique_ID'] = 0
            sample['Source_ID'] = index
            sample['Title'] = data.iloc[i]['Title']
            sample['Date'] = None if pd.isna(data.iloc[i]['Date']) else data.iloc[i]['Date']
            sample['Source'] = data.iloc[i]['Source']
            if 'Categories' in data.columns and not pd.isna(data.iloc[i]['Categories']):
                sample['Categories'] = data.iloc[i]['Categories']
            sample['Text'] = article
            sample['Label'] = 'REFUTES'
            sample['Sentence'] = refute[j]
            sample['Context'] = context

            batch += [copy.deepcopy(sample)]

            generated_counter += 1

        # NEI
        for j in range(len(nei)):
            sample['Unique_ID'] = 0
            sample['Source_ID'] = index
            sample['Title'] = data.iloc[i]['Title']
            sample['Date'] = None if pd.isna(data.iloc[i]['Date']) else data.iloc[i]['Date']
            sample['Source'] = data.iloc[i]['Source']
            if 'Categories' in data.columns and not pd.isna(data.iloc[i]['Categories']):
                sample['Categories'] = data.iloc[i]['Categories']
            sample['Text'] = article
            sample['Label'] = 'NOT ENOUGH INFO'
            sample['Sentence'] = nei[j]
            sample['Context'] = context

            batch += [copy.deepcopy(sample)]

            generated_counter += 1

        generated_stats[0] += len(support)
        generated_stats[1] += len(refute)
        generated_stats[2] += len(nei)
        generated_stats[4] += 1 # Count the number of articles processed
        generated_stats[5] += (len(support)+len(refute)+len(nei)) # Count the number of sentences created

        with open(f'{folder}/chunk_{data.index[0]}.jsonl', 'a', encoding='utf-8') as f:
            for sample in batch:
                f.write(json.dumps(sample, ensure_ascii=False))
                f.write('\n')

        # Also save a clean version
        with open(f'{folder}/chunk_{data.index[0]}_clean.jsonl', 'a', encoding='utf-8') as f:
            for sample in batch:
                clean_sample = {
                    "unique_id": 0,
                    "source_id": sample['Source_ID'],
                    "evidence": sample['Text'],
                    "claim": sample['Sentence'],
                    "label": sample['Label'],
                }
                f.write(json.dumps(clean_sample, ensure_ascii=False))
                f.write('\n')
                
        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"Time taken for item {i}: {elapsed_time:.2f} seconds")

    return generated_stats

# Concatenate the JSONL files into one
def concatenate_files(folder,chunks):
    """
    Concatenate all JSONL files in the specified folder into a single file.
    """
    if not os.path.isdir(folder):
        print(f"Error: '{folder}' is not a valid directory.")
        return  

    id_counter = 0
    with open(f'{folder}/sentences.jsonl', 'w', encoding='utf-8') as outfile:
        for i in chunks:
            chunk_file = f'{folder}/chunk_{i}.jsonl'
            with open(chunk_file, 'r', encoding='utf-8') as infile:
                for line in infile:
                    sample = json.loads(line.strip())
                    sample['Unique_ID'] = id_counter
                    outfile.write(json.dumps(sample, ensure_ascii=False))
                    outfile.write('\n')
                    id_counter += 1

    id_counter = 0  
    with open(f'{folder}/sentences_clean.jsonl', 'w', encoding='utf-8') as outfile:
        for i in chunks:
            chunk_file = f'{folder}/chunk_{i}_clean.jsonl'
            with open(chunk_file, 'r', encoding='utf-8') as infile:
                for line in infile:
                    sample = json.loads(line.strip())
                    sample['unique_id'] = id_counter
                    outfile.write(json.dumps(sample, ensure_ascii=False))
                    outfile.write('\n')
                    id_counter += 1

def shorten_text(text, max_length=1000):
    if (len(text) > max_length):
        # print(f"{len(text)}. Shortening text...")
        # Find the last paragraph break before the max length
        last_break = text.rfind('<br><br>', 0, max_length)
        if last_break == -1:
            # If no break found, truncate at max_length
            text = text[:max_length]
        else:
            # Truncate at the last break
            text = text[:last_break]

    return text

# Compose sentences in parallel
def batch_compose(folder):
    
    if not os.path.isdir(folder):
        print(f"Error: '{folder}' is not a valid directory.")
        return  

    num_cores = multiprocessing.cpu_count()
    df = pd.read_csv(f'{folder}/output.txt', sep=";", escapechar='\\', dtype={'Date': str}, index_col=False)
    
    # Split the DataFrame into chunks for parallel processing
    num_items = len(df)
    chunk_size = num_items // num_cores + 1
    chunks = [df.iloc[i:i + chunk_size] for i in range(0, num_items, chunk_size)]

    # Save the first index of each chunk to an array so we can put them together later
    chunk_headers = [chunk.index[0] for chunk in chunks]

    build_sentences_partial = functools.partial(build_sentences, folder=folder)
    
    with multiprocessing.Pool(processes=num_cores) as pool:
        generated_stats = pool.map(build_sentences_partial, chunks)
    
    # Put the chunks together
    concatenate_files(folder, chunk_headers)

    # Delete chunk files
    for i in chunk_headers:
        if os.path.exists(f'{folder}/chunk_{i}.jsonl'):
            os.remove(f'{folder}/chunk_{i}.jsonl')
        if os.path.exists(f'{folder}/chunk_{i}_clean.jsonl'):
            os.remove(f'{folder}/chunk_{i}_clean.jsonl')

    total_stats = [sum(x) for x in zip(*generated_stats)]
    print(f"Finished generating dataset in folder {folder}/")
    print(f"{total_stats[4]} articles were processed, generating {total_stats[5]} sentences. SUP: {total_stats[0]}({total_stats[0]/total_stats[5]*100:.2f}%). REF: {total_stats[1]}({total_stats[1]/total_stats[5]*100:.2f}%). NEI: {total_stats[2]}({total_stats[2]/total_stats[5]*100:.2f}%).")

def compose_single(folder, file):
    """
    Compose sentences for a single article given its ID.
    """
    data = pd.read_csv(f'{folder}/output.txt', sep=";", escapechar='\\', dtype={'Date': str})
    
    start_time = time.time()
    index = data.index[i]
    if not pd.isna(data.iloc[i]['Text']):
        text = shorten_text(text=data.iloc[i]['Text'])
        article = data.iloc[i]['Text'] 
    else:
        print("Empty article")
    date = data.iloc[i]['Date']
    print(f'i: {i}. Index: {index}. Date: {date}')

    prompt = prompts.get_prompt('Extract')
    prompt += article

    # # Extract main topic and entities
    context = llm_api.request(temperature, seed, prompt)
    print(f'Context: {context}')

    # # Make sentences
    prompt = prompts.get_prompt('Support')
    prompt += f'{prompt} {context} Date: {date}. Main Text: {article}'
    support = llm_api.request(temperature, seed, prompt)
    print(f'Support: {support}')

    # False
    prompt = prompts.get_prompt('Refute')
    prompt += f'{prompt} {context} Date: {date}. Main Text: {article}'
    refute = llm_api.request(temperature, seed, prompt)
    print(f'Refute: {refute}')

    # NEI
    prompt = prompts.get_prompt('NEI')
    prompt += f'{prompt} {context} Date: {date}. Main Text: {article}'
    nei = llm_api.request(temperature, seed, prompt)
    print(f'NEI: {nei}')

    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Time taken for item {i}: {elapsed_time:.2f} seconds")

if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("folder", help="Directory to save the generated sentences.")
    argparser.add_argument("-id", type=int, nargs='?', const=1, dest="id", help="Item ID to compose sentences.")

    args = argparser.parse_args()

    if args.id is not None:
        compose_single(args.folder, args.id)
    else:
        batch_compose(args.folder)
