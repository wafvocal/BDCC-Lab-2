# How Readers Arrive at English Wikipedia, 2017 to 2026

[![CI](https://github.com/wafvocal/wikipedia-clickstream-referral-routes/actions/workflows/ci.yml/badge.svg)](https://github.com/wafvocal/wikipedia-clickstream-referral-routes/actions/workflows/ci.yml)

Search engines bring more readers to Wikipedia than any other route, and
recent reports describe fewer clicks from search pages that show AI
summaries. Total pageviews cannot show whether readers now arrive
differently. This project reads all 77 English monthly clickstream files
from November 2017 to March 2026 (29.9 GB, 2.48 billion referrer and article
pairs, 532.7 billion requests) with Spark, and measures how the mix of
arrival routes changed.

In short: traffic stayed flat between 2018 and 2025, but links between
articles rose from 24% to 36% of arrivals while arrivals without a referrer
fell. Search share fell by 2 to 9 percentage points depending on how
unattributed traffic is treated. The decline sits in the long tail of
ordinary articles, while the 100 most-read articles gained search share.

Built with PySpark 4.1 (Spark SQL, window functions, broadcast joins),
pandas and Matplotlib. The full report is in [`main.ipynb`](main.ipynb).
To read it without Jupyter, open it on
[nbviewer](https://nbviewer.org/github/wafvocal/wikipedia-clickstream-referral-routes/blob/main/main.ipynb)
or download [`main.html`](main.html).

![Share of arrivals by route in the matched months of 2018 and 2025](figures/readme_route_change.png)

## Results

The comparison uses the eight calendar months present in both 2018 and 2025
(January to March, June, July and October to December), with requests
divided by the days in each month and the home page set aside.

| Route | 2018 share | 2025 share | Change | Requests per day |
|---|---|---|---|---|
| Search engine | 46.8% | 44.5% | −2.4 pp | −5.3% |
| Article link | 24.0% | 35.9% | +11.9 pp | +49.2% |
| Unattributed (no referrer) | 25.0% | 16.6% | −8.4 pp | −33.7% |
| Other Wikimedia project | about 2% | about 2% | +0.4 pp | +0.7 million |
| External site | 2.3% | 0.8% | −1.5 pp | −63.3% |
| All routes | | | | 213.5 to 213.0 million (−0.2%) |

- The total held while the mix moved. Links gained 25.2 million requests a
  day, about what the other routes lost.
- Over attributed requests only, search share fell from 62.5% to 53.3%. The
  full change depends on where unattributed arrivals came from; if their
  origin stayed fixed, search share fell by between about 2 and 11 points.
- The long tail, four in five arrivals, lost 3.0 points of search share. The
  100 most-read articles gained 16.0 points, but they hold only 1.4% to 2.1%
  of arrivals.
- At baseline, 79% of the fall in search share happened within the same
  articles (search taking a smaller share of their arrivals), measured with a
  Griliches and Regev shift-share decomposition. This split depends on pairs
  near the release threshold.
- Much of the rise in links and the fall in unattributed arrivals happened
  within 2018, so part of it may reflect how referrers were recorded.

## What this means for a site that depends on referrals

- A flat total can hide a change in routes. Here requests per day moved by
  0.2% while the link share rose by twelve points.
- Route shares should be reported over all traffic and over attributed
  traffic. The unattributed share moves on its own, and the search result
  ranges from −2.4 to −9.2 points depending on it.
- The long tail needs its own view, since the most visible pages moved the
  other way.
- These are shares of the last step before a page view. They do not show
  who the readers were or why they came, so the data cannot say whether AI
  summaries caused any of it.

## Data

The [Wikipedia clickstream](https://meta.wikimedia.org/wiki/Research:Wikipedia_clickstream)
is published monthly by Wikimedia under CC0. Each row counts how often
readers requested one article with one referrer in a month. Referrers are
article titles or the labels `other-search`, `other-external`,
`other-internal`, `other-empty` and `other-other`. Pairs with fewer than ten
requests are removed before release, and the files hold no reader IDs,
sessions or timestamps.

The English files cover 77 of the 101 months in the window. The other 24 are
missing from the archive, including November 2022. No data is stored in this
repository.

## Method

- Spark reads each gzip file once with an explicit schema, stages it as
  Parquet, profiles every raw row (nulls, malformed lines, labels, duplicate
  pairs via 64-bit hashes) and aggregates it into a month by article by route
  table of 9.25 GB.
- One SQL `CASE` expression maps every referrer to one of five routes.
- Shares come from per-day volumes, so month length adds no false cycle.
- Fixed popularity cohorts (ranks 1 to 100, 101 to 1,000, 1,001 to 10,000,
  and the long tail) show where the change happens.
- A shift-share decomposition splits the change in search share into terms
  within articles, between articles, and for titles that entered or left.
- Month-to-month jumps are screened with a modified z-score to separate
  release changes from reader behavior.

## Sensitivity checks

Every headline finding is recomputed with the home page included, over
attributed requests only, with a 2018 popularity ranking, and with floors of
50 and 100 requests per pair. A finding is called stable when it keeps its
sign and stays within half to twice its baseline size.

| Finding | Result across checks |
|---|---|
| Rise of article links | Stable, +11.0 to +12.7 pp |
| Fall of unattributed arrivals | Stable, −8.4 to −11.5 pp |
| Fall of external-site arrivals | Stable, −1.3 to −2.1 pp |
| Fall of search share, all articles | Same direction, −0.3 to −9.2 pp |
| Rise of search share, top 100 | Same direction, +7.7 to +29.3 pp |
| Readers moving to less search-dependent articles | Reverses when the home page is included |

Reconciliation checks confirm that route totals equal article totals in every
month and that the article table holds exactly the usable raw rows.

## Limitations

- The data are monthly aggregates, so every finding describes change without
  explaining it.
- The search decline over all requests (2.4 points) is smaller than the
  month-to-month range of search share within either year, so its size is
  the least certain result. No interval is reported.
- The release threshold hides part of the long tail, and the share of
  requests in small pairs grew over the window.
- Arrivals from AI assistants cannot be told apart from search engines,
  other websites or missing referrers.
- Only English Wikipedia is studied.

## Reproducing the results

You need Python 3.12, Java 17 and about 40 GB of free disk. The reported run
converted the files in 283 minutes on 4 cores of Jojie, the JupyterLab
server of the Asian Institute of Management. Later runs reuse the converted
table and take minutes.

```bash
git clone https://github.com/wafvocal/wikipedia-clickstream-referral-routes.git
cd wikipedia-clickstream-referral-routes
pip install -r requirements.txt jupyterlab
pip install -e . --no-deps
```

Download the English files from
[dumps.wikimedia.org/other/clickstream](https://dumps.wikimedia.org/other/clickstream/)
into one folder per month, `<YYYY-MM>/clickstream-enwiki-<YYYY-MM>.tsv.gz`,
point the code to it and run the notebook top to bottom:

```bash
export CLICKSTREAM_DATA_DIR=/path/to/clickstream
jupyter lab main.ipynb
```

| Variable | Default | Purpose |
|---|---|---|
| `CLICKSTREAM_DATA_DIR` | the Jojie data folder | Folder of monthly files |
| `CLICKSTREAM_WORK_DIR` | `~/clickstream_work` | Converted table and cached results |
| `CLICKSTREAM_SPARK_TMP` | inside the work folder | Spark spill files |
| `CLICKSTREAM_MAX_CORES` | 16 | Upper limit on Spark cores |
| `CLICKSTREAM_MONTHS_PER_BATCH` | 8 | Months converted in parallel |

The conversion stops by itself if the work folder passes 40 GB, and finished
months are recorded, so an interrupted run resumes where it stopped. Figure 2
is a screenshot of `du -sch` taken on Jojie and stored in `figures/`. Every
setting, with the reason for its value, is in `clickroutes/config.py` and is
printed as Table 3 of the report.

## Tests

```bash
pip install pytest
pytest
```

The tests cover the route mapping, the decomposition (its terms must add up
to the observed change), the outlier score, the stability verdicts, the
cohort boundaries and the matched months. The Spark tests start a one-core
local session and are skipped when no Java runtime is found. CI runs lint
and the tests on every push.

## Repository layout

| Path | Contents |
|---|---|
| `main.ipynb`, `main.html` | The report and its HTML export |
| `clickroutes/config.py` | Every path, threshold and Spark setting |
| `clickroutes/session.py` | Spark session sized to the machine |
| `clickroutes/preparation.py` | File discovery, staging, profiling and aggregation |
| `clickroutes/routes.py` | Route mapping and share queries |
| `clickroutes/cohorts.py` | Popularity rankings and cohort tables |
| `clickroutes/decomposition.py` | Shift-share decomposition |
| `clickroutes/explore.py` | Tables of the raw-data section |
| `clickroutes/checks.py` | Release flags, sensitivity reruns and reconciliation |
| `clickroutes/plots.py` | Every figure |
| `figures/` | Saved figures |
| `scripts/readme_figure.py` | Draws the chart at the top of this README from Table 17a |
| `tests/` | Unit tests |

## Project history

This started as the second lab of the Big Data and Cloud Computing course at
the Asian Institute of Management, in a repository named `BDCC-Lab-2`. It
was later given tests, CI, packaging and a review of the report's claims.
The analysis and its numbers come from the original run.
