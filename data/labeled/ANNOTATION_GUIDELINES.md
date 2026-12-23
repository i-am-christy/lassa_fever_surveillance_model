# Annotation guidelines: relevance and entities

The project detects tweets that report Lassa fever activity and extracts where it is happening. Each tweet in `annotation_pool.csv` gets two kinds of labels on its `text_ner` text:

1. `relevant`: 1 or 0
2. `entities`: the places, facilities and organisations named in the text

## 1. Relevance

**1 (relevant)** when the tweet reports or acts on actual Lassa fever activity, the kind of information a surveillance officer would want to see:

- Case or death counts, confirmed or suspected cases, an outbreak, spread to new places ("Ondo records 32 cases", "Lassa kills doctor in Kano")
- Situation reports and epidemiological updates (NCDC sitreps, WHO disease outbreak news, ProMED reports)
- A specific case or exposure: a named or described patient, an infected health worker, a death, an imported case abroad, a personal report of someone being diagnosed
- Response to activity: containment, isolation, contact tracing, deploying teams, opening treatment centres, declaring an emergency, alerts or advisories issued because of an outbreak
- Facilities affected: hospital or ward closed, strike over Lassa exposure

**0 (irrelevant)**:

- Other meanings of "Lassa": the Italian or Hungarian word, a name, a pet, a place mentioned with no disease
- Jokes, insults, curses, metaphors ("Lassa fever must k!ll her", "your mouth like Lassa rat")
- General facts or education with no current activity (what Lassa is, how it spreads, generic prevention tips)
- Research, vaccines, trials, funding, conferences and webinars, unless they report cases
- Opinion, politics or comparisons (COVID vs Lassa) that report no activity
- Lists of diseases where Lassa is just one name ("Ebola, Lassa, Marburg...")

Edge cases:

- An advisory or prevention message counts as 1 only if it refers to current activity ("Following the rise in cases in Bauchi, NCDC urges..."). On its own it is 0.
- A historical figure inside a current report ("cases rose from 1,000 in 2023") is 1. A retrospective or anniversary piece is 0.
- A news digest with several headlines is 1 if one of them reports Lassa activity.
- Truncated tweets: label from what is visible.
- When unsure, ask: would this tweet tell someone that Lassa fever is happening somewhere now? If not, 0.

## 2. Entities

Label every mention in every tweet, relevant or not. Copy each entity exactly as it appears in `text_ner`, including capitalisation and spelling mistakes.

| Label | What | Examples |
|---|---|---|
| `LOC` | Countries, states, LGAs, cities, towns, villages, regions | Nigeria, Ondo State, Owo, Abuja, FCT, Esan West, West Africa, Liberia |
| `FAC` | Named hospitals, treatment centres, laboratories, clinics | Irrua Specialist Teaching Hospital, ISTH, FMC Owo, LUTH, AKTH |
| `ORG` | Named organisations: health agencies, ministries, governments, NGOs, universities, media outlets | NCDC, NCDCgov, WHO, Edo State Ministry of Health, Edo State Government, MSF, Premium Times |

Rules:

- **Longest name, no nesting.** "Edo State Ministry of Health" is one `ORG`; do not also label "Edo State" inside it. "Federal Medical Centre, Owo" is one `FAC`.
- **Keep "State" when written**: "Ondo State", not "Ondo". Leave out "the", trailing punctuation and possessive 's.
- **"Lassa" in "Lassa fever" / "Lassa virus" is not an entity.** Label "Lassa" as `LOC` only when it means the town in Borno State.
- **Handles and hashtag words count when they name an organisation or place**: "NCDCgov", "Fmohnigeria", "Lagos". Personal handles and people's names are not labelled.
- **Not entities**: demonyms (Nigerians, Ghanaian), diseases, generic words ("the state", "the hospital", "health ministry" without a name), dates, numbers.
- A government is `ORG` only when a government word is written: "Ondo govt", "Edo State Government", "Kano State Ministry of Health". A bare state or country name is always `LOC`, even as the subject ("Kebbi confirms 1 death", "Benue State, WHO expands..."). `compile_annotations.py` enforces this for Nigerian state names.
- Any named organisation counts, including companies and football clubs in spam tweets, and abbreviations a reader would recognise (NHW for Nigeria Health Watch, EOC for the national Lassa Fever Emergency Operations Centre).
- A place inside a disease name ("Lassa fever", "Marburg virus", "Lyme disease") is not `LOC`. The compiler skips those occurrences even when the same tweet names the town.

Relevance conventions settled during annotation:

- Officials investigating or ruling out a suspected case ("No confirmed case of Lassa Fever in Ogun") are 1: they respond to suspected activity.
- A tweet whose main claim is that Lassa is killing people now ("Lassa fever is killing Nigerians") is 1 even without numbers or places. A passing mention of "the current outbreak" in a tweet about something else is 0.
- Response visits, training or supplies sent to a hospital because of Lassa are 1. Conferences, research and generic prevention posts are 0.

## Output format

One JSON object per tweet:

```json
{"tweet_id": "948507088602456066", "relevant": 1, "entities": [["NCDC", "ORG"], ["Ondo State", "LOC"]]}
```

List each distinct entity once. `src/labeling/compile_annotations.py` finds every occurrence in the text and turns them into character offsets.
