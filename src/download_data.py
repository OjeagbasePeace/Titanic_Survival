import os
import requests

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(DATA_DIR, exist_ok=True)

URLS = {
    'train.csv': 'https://raw.githubusercontent.com/agconti/kaggle-titanic/master/data/train.csv',
    'test.csv': 'https://raw.githubusercontent.com/agconti/kaggle-titanic/master/data/test.csv'
}

def download_file(url, filename):
    filepath = os.path.join(DATA_DIR, filename)
    print(f"Downloading {filename} to {filepath}...")
    response = requests.get(url)
    response.raise_for_status()
    with open(filepath, 'wb') as f:
        f.write(response.content)
    print(f"Downloaded {filename}")

if __name__ == "__main__":
    for filename, url in URLS.items():
        download_file(url, filename)
