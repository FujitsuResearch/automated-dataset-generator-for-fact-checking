def get_prompt(input):

    format =    '{' \
                    '"Topic": <Insert topic>, ' \
                    '"Entities": ' \
                        '[{"Description": "< Insert Name>":,' \
                            '"Effect": <Insert effect>, ' \
                            '"Story": <Insert Description>' \
                        '}] ' \
                '}'

    num_claims = 3
    output_format = ", ".join([f"\"<Sentence {i}>\"" for i in range(1, num_claims + 1)])

    sentences_per_label = 3
    num_sup = sentences_per_label
    num_nei = sentences_per_label
    num_ref = sentences_per_label
    min_chars = 10
    max_chars = 200

    extract = f'From the following text, identify the main topic that it refers to, and list all the entities (people, organizations, etc) mentioned in the text that were affected by the main topic of the news. List if they are positively affected, negatively affected or neutral. Then, describe how the main text affects each person identified. Your response must be in a JSON format, unformatted, and in one line, as follows {format} '
    
    support = f'You are an expert in natural language generation for fact-checking tasks. Your goal is to create claims with {min_chars} to {max_chars} characters based on the provided evidence, topic, and entity descriptions. \
    The claims should be: \
    	1. Plausible and related to the topic and entities. \
    	2. Are proven to be true by the given evidence.  \
        3. Contains at least one of the entities. \
        4. Directly related to the topic \
        5. Do not add any external information, do not add your own opinion. \
    Your response must be in an array format and in one line, as follows: [{output_format}]'

    refute = f'You are an expert in natural language generation for fact-checking tasks. Your goal is to create claims with {min_chars} to {max_chars} characters based on the provided evidence, topic, and entity descriptions, with the following instructions: \
    1. Modify the "Description" field of the entities by changing names, numbers, locations, etc and create 1 sentence with 1 different modification. \
    2. Modify the "Story" field of the given entities, without altering the entities, to create a different story and create 1 sentence with 1 different modification. \
    3. Based on the entities, create 1 new sentence that has fabricated information in relation to the main text. \
    Do not add any external information, do not add your own opinion. \
    Your response must be in an array format and in one line, as follows: [{output_format}]'

    nei = f'You are an expert in natural language generation for fact-checking tasks. Your goal is to create sentences with {min_chars} to {max_chars} characters, based on the provided evidence, topic, and entity descriptions. \
    The sentences should be: \
        1. Plausible and related to the topic and entities. \
        2. Cannot be definitively proven or disproven solely by the provided "Evidence" text.  \
        3. Does NOT contradict any information present in the "Evidence". \
        4. Introduce information that is missing from the evidence, or making claims about aspects not covered by the evidence. \
        5. Do not mention the evidence. \
        6. Avoid hedging language like "may," "might," "could," "it is possible that," or "perhaps." Present information as if it is a statement, and that its truthfulness cannot be confirmed or denied by the evidence. \
    Your response must be in an array format and in one line, as follows: [{output_format}]'


    news_only = f'Check if the following text is a news article written in English or not. Respond only with 0 for NO and 1 for YES.\n\n'

    match input:
        case 'Extract':
            prompt = extract
        case 'Support':
            prompt = support
        case 'Refute':
            prompt = refute
        case 'NEI':
            prompt = nei
        case 'news_only':
            prompt = news_only
    
    return prompt
    