import mwparserfromhell
import xml.etree.ElementTree as ET
import urllib.parse
from dateutil import parser
import requests
import bz2
import os
import argparse

# Downloads the Wikimedia dump from "url"
def get_dump(folder):

    url = "https://dumps.wikimedia.org/enwikinews/latest/enwikinews-latest-pages-articles.xml.bz2"
    
    # Download the file
    response = requests.get(url, stream=True)
    if response.status_code == 200:
        with open(f"{folder}/dump.bz2", "wb") as file:
            for chunk in response.iter_content(chunk_size=8192):
                file.write(chunk)
        print("Download completed successfully.")

# Decompresses the downloaded dump and saves as xml. This is the raw data with all the unnecessary stuff.
# We need to filter and extract only the actual articles
def extract_bz2(folder):

    # Decompress the bz2 file
    with bz2.BZ2File(f"{folder}/dump.bz2", "rb") as file:
        content = file.read()

    # Save the decompressed content to a new file
    with open(f"{folder}/dump.xml", "wb") as file:
        file.write(content)

    print("Decompression completed successfully.")

# CLean up the xml file to get only the articles
def extract_articles(folder):
    base_url = "https://en.wikinews.org/wiki/" # Base URL of Wikinews to save the link of the originl articles to the database
    count = 0 # Counts how many articles have been saved, for debugging purposes
    
    # Create the database file
    with open(f"{folder}/output.txt", "w+") as w:
        w.write("ID;Title;Date;Source;Categories;Text\n")
        
    with open(f"{folder}/dump.xml", encoding="utf-8") as file:
        # Parse the dump page by page
        for event, element in ET.iterparse(file, events=('end',)):
            if element.tag.endswith('page'):
                categories = []

                # Get only ns=0 (namespace Main), which are the pages of articles, excluding discussions, etc
                ns_element = element.find('.//{http://www.mediawiki.org/xml/export-0.11/}ns')

                # Get rid of redirected pages, to avoid duplicates
                redirect_element = element.find('.//{http://www.mediawiki.org/xml/export-0.11/}redirect')
                
                if ns_element is not None and ns_element.text == '0' and redirect_element is None:

                    plain_text = "" # The body of the article
                    date = "" # The date that the article was posted at

                    # Extract the title of the article
                    title_element = element.find('.//{http://www.mediawiki.org/xml/export-0.11/}title')
                    # if title_element is not None:
                        # print(title_element.text)
                    
                    # Extract the main body of the article
                    text_element = element.find('.//{http://www.mediawiki.org/xml/export-0.11/}text')
                    if text_element is not None:
                        text = text_element.text
                        if text:

                            # Parse it
                            wikicode = mwparserfromhell.parse(text)
                            # print(wikicode)

                            # Extract categories of the article
                            for link in wikicode.filter_wikilinks():
                                if link.title.startswith('Category:'):
                                    category_name = str(link.title).replace('Category:', '').strip()
                                    categories.append(category_name)
                    
                            # Clean up the main body of the article
                            for node in wikicode.nodes:

                                if node.__class__.__name__ == 'Template': # Templates are elements represented as {{element}}

                                    # Extracts the date of the news
                                    if (node.name=='date'): # Either only the date as an individual element
                                        date = str(node.params[-1].value)
                                    if (node.name=='byline'): # Or date and location, so we get only the date
                                        date=node.get('date').value.strip()

                                    # Replaces links to Wikipedia articles to plain text
                                    if (node.name=='w' or node.name=='wikipedia'):
                                        wikicode.replace(node, node.params[-1].value) # Get the last element of the template, either the plain text or the link itself
                                
                                # Removes embedded images from the main body
                                # TODO: Get those images for multimodality
                                if node.__class__.__name__ == 'Wikilink' and (node.title.startswith('File:') or node.title.startswith('Image:')): # Wikilinks are [[link]]
                                    wikicode.remove(node)

                            for section in wikicode.get_sections(include_lead=True, include_headings=True):
                                if (section):
                                    # Only extract the text up to Sources and/or References, so we only get the main body of the news
                                    if (section.get(0).__class__.__name__=="Heading" and (section.get(0).title.strip()=="Sources" or section.get(0).title.strip()=="References")):
                                        break
                                    else:
                                        plain_text += section.strip_code()

                    # Clean up the main body of the articles
                    title_element.text = title_element.text.replace('"','\\"') # Escape quotation marks 
                    title_element.text = title_element.text.replace(";","\;") # Escape commas cuz it's our separator in the dataframe
                    plain_text=plain_text.replace("\n","<br>") # Escape linebreaks
                    plain_text=plain_text.replace(";","\;") # Escape commas cuz it's our separator in the dataframe
                    encoded_title = urllib.parse.quote(title_element.text) # Creates the URL link with the title of the article
                    if (date): # Parses the date to YYYYMMDD format
                        parsed_date = parser.parse(date)
                        # date= f"{str(parsed_date.year)}{str(parsed_date.month)}{str(parsed_date.day)}"
                        date = parsed_date.strftime("%Y%m%d")

                    # Saves current article to our database
                    with open(f"{folder}/output.txt", "a") as w:
                        w.write(str(count))
                        w.write(";")
                        w.write(title_element.text)
                        w.write(";")
                        w.write(date)
                        w.write(";")
                        w.write(base_url+encoded_title)
                        w.write(";")
                        for category in categories:
                            w.write("[")
                            w.write(category)
                            w.write("]")
                            w.write(",")
                        w.write(";")
                        w.write(plain_text)
                        w.write("\n")

                    count+=1

                # Clean up the memory
                element.clear()
                
                # For testing, only extract "count" number of entries
                # if (count==5):
                #     exit()

def main(folder):

    if not os.path.isdir(folder):
        # print(f"Error: '{folder}' is not a valid directory.")
        print(f"Folder '{folder}' does not exist. Creating it...")
        os.mkdir(folder)
        # return

    print(f"Processing files in folder: {folder}")

    # Check if the dump file exists, if not, download it
    if not os.path.exists(f'{folder}/dump.bz2'):
        print("Downloading the Wikimedia dump...")
        get_dump(folder)
    
    # Decompress the downloaded dump
    print("Decompressing the Wikimedia dump...")
    extract_bz2(folder)

    # Extract articles from the decompressed dump
    print("Extracting articles from the Wikimedia dump...")
    extract_articles(folder)

if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("folder", help="Directory to save the wikinews dump.")

    args = argparser.parse_args()
    main(args.folder)
    