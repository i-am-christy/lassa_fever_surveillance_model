"""Scrape Lassa fever news from NCDC, WHO, NewsAPI and Google News RSS into data/raw/other_platforms_lassa_data.csv."""
import os
from pathlib import Path

import requests
from bs4 import BeautifulSoup
import feedparser
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

newsapi_key = os.environ.get("NEWSAPI_KEY")
if not newsapi_key:
    raise SystemExit(f"NEWSAPI_KEY not found. Add it to {ROOT / '.env'}")
output_file = ROOT / "data" / "raw" / "other_platforms_lassa_data.csv"

data = []

#scrape NCDC website
print("Scraping NCDC Website")
ncdc_url = "https://ncdc.gov.ng/news"

response = requests.get(ncdc_url)

soup = BeautifulSoup(response.content, "html.parser")

articles = soup.find_all("div", class_="news-content")

for article in articles:
    title = article.find("h3").text.strip()
    link = article.find("a")["href"]
    date = article.find("span", class_="date").text.strip()
    data.append(["NCDC", title, date, link])

#scrape from WHONigeria
print("Scraping WHO Nigeria Website")
who_url = "https://www.who.int/emergencies/disease-outbreak-news"

response = requests.get(who_url)

soup = BeautifulSoup(response.content, "html.parser")

for item in soup.find_all("div", class_="link-container"):
    title = item.text.strip()
    link = "https://www.who.int" + item["href"]
    date = item.find("span", class_="date").text.strip()
    data.append(["WHO", title, date, link])

#fetch from NewsAPI
print("Fetching NewsAPI articles")

newsapi_url = f"https://newsapi.org/v2/everything?q=Lassa+fever+Nigeria&apiKey={newsapi_key}"

response = requests.get(newsapi_url).json()

for article in response.get("articles", []):
    data.append([
        "NewsAPI",
        article.get("title", ""),
        article.get("publishedAt", ""),
        article.get("url", "")
    ])

#fetch from google News RSS
print("Fetching Google News RSS...")
rss_url = "https://news.google.com/rss/search?q=Lassa+fever+Nigeria"

feed = feedparser.parse(rss_url)

for entry in feed.entries:
    data.append([
        "GoogleNews",
        entry.title,
        entry.published,
        entry.link
    ])

#save to csv
print(f"Saving {len(data)} records to csv...")

df = pd.DataFrame(data, columns=["Source", "Title", "Date", "Link"])
df.to_csv(output_file, index=False, encoding="utf-8")