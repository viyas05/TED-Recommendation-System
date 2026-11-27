
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT / "ted_talks_preprocessed.csv"
OUTPUT_FILE = ROOT / "ted_talk_thumbnails.csv"

API_URL = "https://www.ted.com/services/v1/oembed.json"

talks = pd.read_csv(INPUT_FILE)

talks = talks[["title", "url"]].dropna(subset=["url"])
talks["url"] = talks["url"].astype(str).str.strip()
talks = talks[talks["url"] != ""].drop_duplicates(subset=["url"])

results = {}

if OUTPUT_FILE.exists():
    old = pd.read_csv(OUTPUT_FILE)
    for _, row in old.iterrows():
        if row.get("status") == "success":
            results[row["url"]] = row.to_dict()

session = requests.Session()
session.headers.update({
    "User-Agent": "TED-Talks-Thumbnail-Collector/1.0"
})

total = len(talks)

print("Total unique TED talks:", total)
print("Already fetched:", len(results))

for _, row in talks.iterrows():
    title = str(row["title"])
    url = str(row["url"])

    if url in results:
        continue

    record = {
        "title": title,
        "url": url,
        "thumbnail_url": "",
        "status": "failed",
        "error": "",
    }

    for attempt in range(3):
        try:
            response = session.get(
                API_URL,
                params={"url": url},
                timeout=25,
            )
            response.raise_for_status()
            data = response.json()

            thumbnail = data.get("thumbnail_url")

            if thumbnail:
                record["thumbnail_url"] = thumbnail
                record["status"] = "success"
            else:
                record["error"] = "No thumbnail returned"

            break

        except requests.RequestException as error:
            record["error"] = str(error)[:250]

            if attempt < 2:
                time.sleep(5 * (attempt + 1))

        except ValueError:
            record["error"] = "Invalid JSON response"
            break

    results[url] = record

    processed = len(results)

    if processed % 25 == 0 or processed == total:
        output = pd.DataFrame(results.values())
        output.to_csv(
            OUTPUT_FILE,
            index=False,
            encoding="utf-8-sig",
        )

        successful = sum(
            item["status"] == "success"
            for item in results.values()
        )

        print(
            f"Progress: {processed}/{total} | "
            f"Successful: {successful}"
        )

    time.sleep(0.5)

pd.DataFrame(results.values()).to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig",
)

successful = sum(
    item["status"] == "success"
    for item in results.values()
)

print("\nTHUMBNAIL COLLECTION FINISHED")
print("Total talks:", total)
print("Successful thumbnails:", successful)
print("Failed thumbnails:", total - successful)
print("Output:", OUTPUT_FILE)
