"""Verify CSV identifiers by searching arXiv for each paper title."""

import argparse
import csv
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

ATOM = "{http://www.w3.org/2005/Atom}"


def normalized_title(title: str) -> str:
    return " ".join(re.findall(r"\w+", title.casefold()))


def search_title(title: str) -> list[tuple[str, str]]:
    query = urllib.parse.urlencode({"search_query": f'ti:"{title}"', "max_results": 10})
    with urllib.request.urlopen(f"https://export.arxiv.org/api/query?{query}", timeout=45) as response:
        feed = ET.fromstring(response.read())
    return [
        (
            re.sub(r"v\d+$", "", entry.findtext(f"{ATOM}id", "").rsplit("/abs/", 1)[-1]),
            " ".join(entry.findtext(f"{ATOM}title", "").split()),
        )
        for entry in feed.findall(f"{ATOM}entry")
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", default="data/prebuilt/papers.csv")
    args = parser.parse_args()
    with open(args.csv, encoding="utf-8", newline="") as source:
        papers = list(csv.DictReader(source))
    failures = 0
    for index, row in enumerate(papers):
        if index:
            time.sleep(3.1)
        matches = [item for item in search_title(row["title"]) if normalized_title(item[1]) == normalized_title(row["title"])]
        ok = any(aid == row["arxiv_id"] for aid, _ in matches)
        failures += not ok
        print(f"{row['paper_id']}: {'OK' if ok else 'MISMATCH'} {row['arxiv_id']} | {row['title']} | {matches}", flush=True)
    print(f"Verified {len(papers) - failures}/{len(papers)} titles")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
