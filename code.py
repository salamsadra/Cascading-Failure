import math
import time
import requests
from bs4 import BeautifulSoup
import csv
import os
from urllib3.util.retry import Retry
from requests.adapters import HTTPAdapter

BASE = "https://finance.yahoo.com/markets/crypto/all/?start={start}&count=100"

all_names = []
total = 8986
per_page = 100
pages = math.ceil(total / per_page)

# Create output path
output_path = r"D:\Sadra Foroutan\Cascading Failures in DeFi Liquidity\crypto_names.csv"
os.makedirs(os.path.dirname(output_path), exist_ok=True)

headers = {
    "User-Agent": "Mozilla/5.0"
}

# Set up session with retry strategy
session = requests.Session()
retry_strategy = Retry(
    total=3,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"]
)
adapter = HTTPAdapter(max_retries=retry_strategy)
session.mount("http://", adapter)
session.mount("https://", adapter)

for i in range(pages):
    start = i * per_page
    url = BASE.format(start=start)
    try:
        r = session.get(url, headers=headers, timeout=10)
        r.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"Error fetching page {i+1}: {e}")
        time.sleep(3)
        continue
    
    soup = BeautifulSoup(r.text, "html.parser")

    # Find the main crypto table
    table = soup.find("table")
    if not table:
        continue

    # Find header index for the Name column
    headers_row = table.find("thead").find_all("th")
    name_idx = None
    for idx, th in enumerate(headers_row):
        if th.get_text(strip=True) == "Name":
            name_idx = idx
            break

    if name_idx is None:
        continue

    # Extract each row's Name cell
    for tr in table.find("tbody").find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) <= name_idx:
            continue
        name = tds[name_idx].get_text(strip=True)
        all_names.append(name)

    print(f"Scraped page {i+1}/{pages} - Total names: {len(all_names)}")
    time.sleep(1)  # be polite to Yahoo

# Save to CSV
print(f"\nSaving {len(all_names)} crypto names to CSV...")
with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['Crypto Name'])
    for name in all_names:
        writer.writerow([name])

print(f"Successfully saved to: {output_path}")
print(f"Total cryptos scraped: {len(all_names)}")  # should be close to 8986