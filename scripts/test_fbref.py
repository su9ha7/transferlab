import requests
import pandas as pd
from io import StringIO

url = "https://fbref.com/en/comps/9/10728/standard/2020-2021-Premier-League-Stats"

headers = {
    "User-Agent": "Mozilla/5.0"
}

print("Requesting FBref...")

response = requests.get(url, headers=headers, timeout=30)

print("Status code:", response.status_code)

if response.status_code == 200:
    tables = pd.read_html(StringIO(response.text))
    print("Tables found:", len(tables))

    for i, table in enumerate(tables):
        print(f"Table {i}:", table.shape)

else:
    print("FBref rejected the request.")