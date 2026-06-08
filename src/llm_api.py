import os
import json
import time
from openai import AzureOpenAI
import openai

# API info
# export AZURE_OPENAI_ENDPOINT=$(cat api.env | grep AZURE_OPENAI_ENDPOINT | cut -d '=' -f2 | tr -d '"')
# export AZURE_OPENAI_KEY=$(cat api.env | grep AZURE_OPENAI_KEY | cut -d '=' -f2 | tr -d '"')

def request(temperature, seed, message):

    # Modify this accordingly. If you are using a different client, library, or LLM calling method, change below.
    model = "gpt-4.1"
    client = AzureOpenAI(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_KEY"),  
        api_version="2025-01-01-preview", # Modify this accordingly
    )

    messages = [
        {
            "role": "user",
            "content": message
        }
    ]

    # Repeats this to give the API a few tries
    attempt = 0
    attempts = 10
    status = None
    response = None
    while response is None and attempt < attempts:
        try: 
            res = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                seed=seed
            )
            # print(res)
            if (res.choices[0].finish_reason != "stop"):
                print("API did not finish the response correctly.")
                return 0
            response = res.choices[0].message.content
            # return response
        except openai.BadRequestError as e:
            print(e.status_code)
            status = e.status_code
            # response = e.error
            if (status == 400) or (status==200):
                print("Content filtered")
                return 0
        except openai.RateLimitError as e:
            print("Rate limit exceeded.")
            attempt += 1
            wait_time = 2 ** (5+attempt) # 1st attempt: 32 seconds, 2nd: 64 seconds, 3rd: 
            time.sleep(wait_time)
            continue
        except Exception as e:
            print(f"An error occurred: {e}")
            continue
    try:
        decoded = json.loads(response)
        return decoded
    except:
        print("Failed to decode the response as JSON.")
        print(response)
        return 0
    exit()
