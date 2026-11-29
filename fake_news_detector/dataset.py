"""Dataset loader for the Fake News Detector.

Loading priority
----------------
1. **Kaggle CSV files** — ``data/True.csv`` + ``data/Fake.csv``
   (from https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
2. **Built-in examples** — 200 curated headlines shipped with the package

Run ``python download_dataset.py`` to fetch the Kaggle files automatically.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_REUTERS_PREFIX_RE = re.compile(r"^.{0,80}\(Reuters\)\s*[-–—:]\s*", re.IGNORECASE)


# ═══════════════════════════════════════════════════════════════════════════
#  CSV loaders
# ═══════════════════════════════════════════════════════════════════════════

def _strip_wire_dateline(series: pd.Series) -> pd.Series:
    """Remove wire-service dateline prefixes like 'WASHINGTON (Reuters) - '
    so the model does not rely on source-tag leakage."""
    cleaned = series.fillna("").str.replace(_REUTERS_PREFIX_RE, "", regex=True)
    return cleaned.str.replace(r"\bReuters\b", "", regex=True, case=False)


def _load_kaggle_csvs() -> pd.DataFrame | None:
    """Try to load Kaggle True.csv / Fake.csv from the data/ folder."""
    true_path = _DATA_DIR / "True.csv"
    fake_path = _DATA_DIR / "Fake.csv"
    if not (true_path.exists() and fake_path.exists()):
        return None

    df_real = pd.read_csv(true_path)
    df_fake = pd.read_csv(fake_path)

    real_titles = df_real["title"].fillna("")
    fake_titles = df_fake["title"].fillna("")
    real_bodies = _strip_wire_dateline(df_real["text"])
    fake_bodies = df_fake["text"].fillna("")

    # Include both full articles (title + body) and standalone titles, plus
    # curated headlines, so the local model handles short headlines and long articles.
    frames = [
        pd.DataFrame({"text": real_titles + " " + real_bodies, "label": 0}),
        pd.DataFrame({"text": fake_titles + " " + fake_bodies, "label": 1}),
        pd.DataFrame({"text": real_titles, "label": 0}),
        pd.DataFrame({"text": fake_titles, "label": 1}),
        pd.DataFrame(_SAMPLES, columns=["text", "label"]),
    ]

    df = pd.concat(frames, ignore_index=True)
    df = df[df["text"].str.strip().astype(bool)]  # drop empty rows
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════
#  Built-in labelled examples  (200 headlines: 100 real + 100 fake)
# ═══════════════════════════════════════════════════════════════════════════

_SAMPLES: list[tuple[str, int]] = [
    # ── REAL (0) ────────────────────────────────────────────────────────────
    ("Supreme Court rules in favor of healthcare reform act", 0),
    ("Stock market closes with moderate gains amid trade talks", 0),
    ("NASA successfully launches Mars rover mission", 0),
    ("New study finds link between air pollution and respiratory illness", 0),
    ("Federal Reserve raises interest rates by quarter point", 0),
    ("Unemployment rate drops to lowest level in a decade", 0),
    ("Scientists discover high levels of microplastics in ocean water", 0),
    ("City council approves new public transportation plan", 0),
    ("WHO reports declining malaria cases in sub-Saharan Africa", 0),
    ("International Space Station crew completes successful spacewalk", 0),
    ("Climate summit ends with new emission reduction pledges", 0),
    ("Researchers develop promising vaccine candidate for tropical disease", 0),
    ("Central bank adjusts monetary policy in response to inflation data", 0),
    ("New report reveals gap in education funding across states", 0),
    ("Tech companies announce joint initiative on data privacy standards", 0),
    ("Earthquake measuring 5.6 strikes coastal region no casualties reported", 0),
    ("Annual GDP growth reaches 2.3 percent according to government data", 0),
    ("Wildlife conservation efforts lead to recovery of endangered species", 0),
    ("Local hospital opens new wing dedicated to cancer research", 0),
    ("International trade agreement signed between European and Asian nations", 0),
    ("Police department implements community policing reforms", 0),
    ("University study links regular exercise to improved mental health", 0),
    ("Government releases annual report on cybersecurity threats", 0),
    ("Renewable energy investments surpass fossil fuels for first time", 0),
    ("Census data shows population growth in suburban areas", 0),
    ("Public health officials recommend updated vaccination schedule", 0),
    ("Transportation department announces highway infrastructure upgrades", 0),
    ("Archaeological team uncovers ancient settlement in Mediterranean region", 0),
    ("New legislation aims to protect consumer data privacy rights", 0),
    ("Scientists observe high temperatures in Arctic breaking previous records", 0),
    ("European Union approves new regulations on artificial intelligence", 0),
    ("Research team publishes findings on deep ocean biodiversity", 0),
    ("City announces plan to add 500 new affordable housing units", 0),
    ("National weather service issues drought warning for central plains", 0),
    ("Hospital network reports 12 percent decrease in readmission rates", 0),
    ("Economists predict moderate growth in emerging markets next quarter", 0),
    ("New bridge construction project to ease downtown traffic congestion", 0),
    ("University receives grant to study impact of social media on youth", 0),
    ("Local farmers market expands to include more organic produce vendors", 0),
    ("Annual flu vaccination campaign begins across public health clinics", 0),
    ("State education board adopts new mathematics curriculum standards", 0),
    ("International maritime organization sets stricter fuel emission limits", 0),
    ("Park service reports record number of visitors to national parks", 0),
    ("Central bank governor discusses plans for digital currency pilot program", 0),
    ("New satellite data reveals accelerating glacier retreat in Greenland", 0),
    ("City water treatment plant completes major infrastructure upgrade", 0),
    ("Lawmakers debate proposed changes to immigration policy", 0),
    ("Research hospital begins clinical trials for new Alzheimer treatment", 0),
    ("Regional airport expansion project receives environmental clearance", 0),
    ("Survey finds majority of teachers support increased classroom technology", 0),
    ("Energy department releases updated guidelines for building efficiency", 0),
    ("Coast guard rescues crew of fishing vessel during tropical storm", 0),
    ("New study examines effects of remote work on employee productivity", 0),
    ("Municipal bond market remains stable despite economic uncertainty", 0),
    ("Federal agency proposes new rules for autonomous vehicle testing", 0),
    ("University researchers map high-risk zones for urban flooding", 0),
    ("International health summit addresses antibiotic resistance strategies", 0),
    ("City transit authority introduces electric bus fleet to reduce emissions", 0),
    ("Department of agriculture releases annual crop yield report", 0),
    ("Technology sector leads job growth in quarterly employment report", 0),
    ("New policy requires companies to disclose carbon emissions annually", 0),
    ("Wildlife biologists track migration patterns using GPS collar data", 0),
    ("Infrastructure bill allocates funds for rural broadband expansion", 0),
    ("Medical journal publishes peer-reviewed study on sleep and cognition", 0),
    ("Trade deficit narrows as exports rise in manufacturing sector", 0),
    ("City launches program to retrofit older buildings for earthquake safety", 0),
    ("International space agencies collaborate on lunar research station", 0),
    ("Education nonprofit reports improvement in student literacy scores", 0),
    ("Central bank minutes reveal divided opinions on rate adjustment timing", 0),
    ("New recycling initiative aims to reduce landfill waste by 30 percent", 0),
    ("Scientists use CRISPR technology to develop drought-resistant crops", 0),
    ("Government report analyzes trends in healthcare spending per capita", 0),
    ("Metro system expansion adds three new stations to serve commuters", 0),
    ("Pacific island nations call for urgent action on rising sea levels", 0),
    ("Food safety authority recalls contaminated batch of frozen vegetables", 0),
    ("Labor department data shows wage growth outpacing inflation for first time", 0),
    ("Astronomers detect high-energy radio signal from distant galaxy", 0),
    ("City pilot program tests smart traffic lights to reduce commute times", 0),
    ("National library digitizes collection of historical manuscripts", 0),
    ("New bilateral trade deal expected to boost agricultural exports", 0),
    ("Researchers find link between gut microbiome diversity and immune response", 0),
    ("State government allocates emergency funds after wildfire damage", 0),
    ("Annual technology conference showcases advances in quantum computing", 0),
    ("Public transportation ridership increases following fare reduction program", 0),
    ("Environmental agency tightens regulations on industrial water discharge", 0),
    ("University study analyzes long-term effects of early childhood education", 0),
    ("Central bank stress test results show banking sector remains resilient", 0),
    ("City council votes to expand bicycle lane network by 40 kilometers", 0),
    ("New international treaty targets reduction of plastic waste in oceans", 0),
    ("Pharmaceutical company reports positive phase three trial results", 0),
    ("Geologists publish updated seismic risk assessment for west coast", 0),
    ("State pension fund reports 7 percent return on investments this year", 0),
    ("Health ministry launches nationwide campaign to promote mental wellness", 0),
    ("New desalination plant to provide drinking water for 500000 residents", 0),
    ("International court rules on maritime border dispute between nations", 0),
    ("Department of energy invests in next-generation battery storage research", 0),
    ("Municipal government streamlines permit process for small businesses", 0),
    ("Climate scientists release updated projections for global temperature rise", 0),
    ("Railway authority announces high-speed rail link between major cities", 0),
    ("Nonprofit organization distributes 10000 meals during holiday season", 0),
    ("Securities regulator proposes new transparency rules for hedge funds", 0),

    # ── FAKE (1) ────────────────────────────────────────────────────────────
    ("SHOCKING: Secret government mind-control program exposed!", 1),
    ("Scientists confirm the Earth is actually flat new evidence inside", 1),
    ("Exposed: Vaccines cause autism according to suppressed CDC study", 1),
    ("BREAKING: Aliens have made contact with world leaders", 1),
    ("You won't believe what this politician said – career is OVER!", 1),
    ("Exposed: Secret society controls the entire world economy", 1),
    ("Miracle cure for cancer discovered but Big Pharma is hiding it", 1),
    ("Celebrity secretly a lizard person undercover photos leaked", 1),
    ("Government puts mind-controlling chemicals in drinking water", 1),
    ("The moon landing was faked declassified documents prove it", 1),
    ("BREAKING: Popular fast food chain uses human meat in burgers", 1),
    ("Scientists prove 5G towers cause deadly virus to spread", 1),
    ("SHOCKING TRUTH: Election was 100% rigged by foreign hackers", 1),
    ("Famous actor found alive on secret island after faking death", 1),
    ("EXPOSED: Government weather machine causes all natural disasters", 1),
    ("Alert: Drinking bleach cures all known diseases doctors confirm", 1),
    ("Secret underground tunnels discovered beneath major cities worldwide", 1),
    ("PROOF: Time traveler from 2050 reveals future catastrophe", 1),
    ("Exposed: All mainstream media controlled by single billionaire family", 1),
    ("SHOCKING: Technology company implanting microchips in users", 1),
    ("New world order plan to eliminate half the population leaked", 1),
    ("BREAKING: Ocean levels actually falling not rising scientists lied", 1),
    ("Exposed: Mobile phones give you cancer government cover up", 1),
    ("ALERT: Planet will be destroyed by asteroid next month NASA hiding truth", 1),
    ("Doctors baffled: This one weird trick cures diabetes instantly", 1),
    ("PROOF: Dinosaurs never existed fossils were planted by scientists", 1),
    ("BREAKING: Government admits chemtrails are real spraying population", 1),
    ("Exposed: Banks secretly stealing money from every account worldwide", 1),
    ("SHOCKING: AI robots planning to overthrow human civilization next year", 1),
    ("Secret document proves the sun revolves around the earth", 1),
    ("BREAKING: World leaders secretly replaced by clones insiders reveal", 1),
    ("EXPOSED: Tap water contains nanobots that track your location", 1),
    ("PROOF: Ancient pyramids were built by extraterrestrial visitors", 1),
    ("SHOCKING: Hospital caught harvesting organs from living patients", 1),
    ("Alert: WiFi signals cause brain tumors massive study covered up", 1),
    ("BREAKING: Government secretly controls weather using HAARP facility", 1),
    ("Exposed: Food companies add addictive chemicals to make you obese", 1),
    ("PROOF: The Bermuda Triangle is a portal to another dimension", 1),
    ("SHOCKING: Entire city disappears overnight government denies everything", 1),
    ("BREAKING: Cure for all diseases found in Amazon rainforest hidden by pharma", 1),
    ("Exposed: Social media apps secretly recording all conversations", 1),
    ("ALERT: Sunscreen actually causes cancer dermatologists exposed", 1),
    ("PROOF: Antarctica is not a continent but a massive ice wall hiding lands beyond", 1),
    ("SHOCKING: School textbooks deliberately rewriting history to control minds", 1),
    ("BREAKING: Underground alien base discovered beneath US military facility", 1),
    ("Exposed: Electric cars emit radiation that causes infertility", 1),
    ("PROOF: Major earthquakes are caused by secret government experiments", 1),
    ("SHOCKING: Supermarket chains sell fake produce made of plastic", 1),
    ("BREAKING: Scientists hiding evidence that humans lived alongside dinosaurs", 1),
    ("Exposed: Central banks planning to confiscate all private savings next year", 1),
    ("ALERT: Common household cleaner cures every virus known to mankind", 1),
    ("PROOF: Mars has thriving cities that NASA refuses to show public", 1),
    ("SHOCKING: Famous monument is actually a secret antenna controlling minds", 1),
    ("BREAKING: Internet will be shut down permanently by governments worldwide", 1),
    ("Exposed: Airline pilots confirm chemtrails are real in leaked memo", 1),
    ("PROOF: Gravity is a hoax invented to prevent people from discovering truth", 1),
    ("SHOCKING: This common food destroys your organs doctors refuse to tell you", 1),
    ("BREAKING: World government secretly formed at closed door summit", 1),
    ("Exposed: Hospital ventilators intentionally designed to harm patients", 1),
    ("ALERT: Government adding tracking devices to all new vehicles sold", 1),
    ("PROOF: The ocean is only 50 feet deep scientists have been lying", 1),
    ("SHOCKING: Entire species of animals being hidden by zoos worldwide", 1),
    ("BREAKING: Volcano eruptions are caused by underground nuclear tests", 1),
    ("Exposed: Recycling is a scam all recyclables go directly to landfill", 1),
    ("PROOF: Sleep is unnecessary and doctors promote it to sell medication", 1),
    ("SHOCKING: Trees are actually surveillance devices planted by government", 1),
    ("BREAKING: Popular vitamin supplement found to contain mind control agent", 1),
    ("Exposed: Hurricanes are created and steered by secret military technology", 1),
    ("ALERT: All bottled water contains microchips for population tracking", 1),
    ("PROOF: North Pole does not exist satellite images are fabricated", 1),
    ("SHOCKING: Famous university caught faking all research for 50 years", 1),
    ("BREAKING: Oxygen levels being secretly reduced to control population growth", 1),
    ("Exposed: Commercial flights have hidden cameras watching every passenger", 1),
    ("PROOF: Rain is artificially created by chemicals sprayed from planes", 1),
    ("SHOCKING: This one plant cures every disease but government made it illegal", 1),
    ("BREAKING: Underground civilization discovered living beneath major city", 1),
    ("Exposed: Clock towers worldwide contain mind-control frequency emitters", 1),
    ("ALERT: All digital photos contain hidden data selling your identity", 1),
    ("PROOF: The sun is actually cold NASA has been lying to humanity", 1),
    ("SHOCKING: Every election in history has been predetermined by elites", 1),
    ("BREAKING: Scientists create immortality serum but withholding from public", 1),
    ("Exposed: Street lights emit frequencies that make population compliant", 1),
    ("PROOF: Birds are government drones used for surveillance purposes", 1),
    ("SHOCKING: DNA tests reveal all world leaders are secretly related", 1),
    ("BREAKING: Entire continent hidden from maps by global conspiracy", 1),
    ("Exposed: Hospital hand sanitizer actually weakens immune system deliberately", 1),
    ("ALERT: Stars in the sky are artificial lights placed by military satellites", 1),
    ("PROOF: Human trafficking ring operates from popular pizza restaurant chain", 1),
    ("SHOCKING: Commercial airlines secretly dumping toxic waste over cities", 1),
    ("BREAKING: All Nobel Prize winners are actors hired to push agenda", 1),
    ("Exposed: Toothpaste contains chemicals that lower intelligence over time", 1),
    ("PROOF: International space station is actually a Hollywood set", 1),
    ("SHOCKING: Entire pandemic was planned decade in advance by shadow council", 1),
    ("BREAKING: Library books contain subliminal messages to brainwash readers", 1),
    ("Exposed: Mountains are ancient giant trees cut down by previous civilizations", 1),
    ("ALERT: Government releasing mind control gas through air conditioning systems", 1),
    ("PROOF: All professional sports outcomes are scripted years in advance", 1),
    ("SHOCKING: Common breakfast cereal found to contain tracking nanobots", 1),
    ("BREAKING: Scientists prove parallel universe exists and government hides portal", 1),
    ("Exposed: Traffic cameras are facial recognition systems feeding secret database", 1),
    ("PROOF: Earth is actually hollow and advanced civilization lives inside", 1),
]


# ═══════════════════════════════════════════════════════════════════════════
#  Public API
# ═══════════════════════════════════════════════════════════════════════════

def load_dataset() -> pd.DataFrame:
    """Return the best available dataset as a DataFrame with columns
    ``text`` (str) and ``label`` (0 = real, 1 = fake).

    Checks for Kaggle CSVs first, falling back to the built-in examples.
    """
    # 1. Kaggle CSVs
    df = _load_kaggle_csvs()
    if df is not None:
        print(f"📂 Loaded Kaggle dataset  ({len(df):,} samples from data/True.csv + data/Fake.csv)")
        return df

    # 2. Built-in
    print(f"📂 Using built-in dataset  ({len(_SAMPLES)} samples)")
    return pd.DataFrame(_SAMPLES, columns=["text", "label"])
