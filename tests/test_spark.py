"""Route mapping and the shift-share decomposition on tiny Spark data."""
import shutil

import pandas as pd
import pytest

from clickroutes import config
from clickroutes.decomposition import decomposition_sql, summarize
from clickroutes.routes import ROUTE_CASE_SQL

pyspark = pytest.importorskip('pyspark')
if shutil.which('java') is None:
    pytest.skip('no Java runtime', allow_module_level=True)


@pytest.fixture(scope='module')
def spark():
    from pyspark.sql import SparkSession
    session = (SparkSession.builder.master('local[1]')
               .appName('clickroutes-tests')
               .config('spark.sql.shuffle.partitions', 1)
               .config('spark.ui.enabled', 'false')
               .getOrCreate())
    yield session
    session.stop()


def test_every_label_gets_one_route(spark):
    prevs = ['other-search', 'other-external', 'other-internal',
             'other-empty', 'other-other', 'other-new', 'Some_article']
    frame = spark.createDataFrame([(p,) for p in prevs], ['prev'])
    frame.createOrReplaceTempView('labels')
    got = dict(spark.sql(
        f'SELECT prev, {ROUTE_CASE_SQL} AS route FROM labels').collect())
    assert got == {
        'other-search': 'search', 'other-external': 'external',
        'other-internal': 'wikimedia', 'other-empty': 'unattributed',
        'other-other': 'unattributed', 'other-new': 'unmapped',
        'Some_article': 'link'}


def _article_routes(spark):
    # month, title, search, link, unattributed, wikimedia, external
    rows = [
        ('2018-01', 'A', 60, 20, 20, 0, 0),
        ('2018-01', 'B', 10, 30, 10, 0, 0),
        ('2018-01', 'Gone', 5, 5, 0, 0, 0),
        ('2018-01', config.EXCLUDED_TITLE, 1, 0, 99, 0, 0),
        ('2025-01', 'A', 40, 50, 10, 0, 0),
        ('2025-01', 'B', 20, 40, 0, 0, 0),
        ('2025-01', 'New', 30, 0, 0, 0, 0),
        ('2025-01', config.EXCLUDED_TITLE, 1, 0, 49, 0, 0),
    ]
    columns = ['month', 'curr'] + [f'n_{r}' for r in config.ROUTES]
    frame = pd.DataFrame(rows, columns=columns)
    frame['days'] = 31
    spark.createDataFrame(frame).createOrReplaceTempView('article_routes')
    spark.createDataFrame(pd.DataFrame(
        {'curr': ['A'], 'cohort': ['1–100']})).createOrReplaceTempView(
        'rank_full')


def test_decomposition_terms_add_up_to_the_change(spark):
    _article_routes(spark)
    terms = spark.sql(decomposition_sql(['2018-01'], ['2025-01'])
                      ).toPandas()
    row = summarize(terms).iloc[0]
    # Main_Page is set aside: 2018 search 75 of 160, 2025 search 90 of 190
    assert row['search_share_early_%'] == pytest.approx(100 * 75 / 160)
    assert row['search_share_late_%'] == pytest.approx(100 * 90 / 190)
    assert abs(row['residual_pp']) < 1e-9
    assert row['matched_titles'] == 2
    assert row['entering_titles'] == 1 and row['exiting_titles'] == 1
    # New relies on search more than average, so its entry term is positive
    assert row['entry_pp'] > 0
