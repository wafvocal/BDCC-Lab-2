"""Pure helpers: months, outlier scores, verdicts and cohorts."""
import numpy as np
import pytest

from clickroutes import config
from clickroutes.checks import modified_z, verdict
from clickroutes.cohorts import assign_cohort
from clickroutes.decomposition import matched_months
from clickroutes.preparation import days_in_month, month_range


def test_month_range_is_inclusive_and_crosses_years():
    assert month_range('2017-11', '2018-02') == [
        '2017-11', '2017-12', '2018-01', '2018-02']


@pytest.mark.parametrize('month, days', [
    ('2024-02', 29), ('2025-02', 28), ('2025-04', 30), ('2025-12', 31)])
def test_days_in_month(month, days):
    assert days_in_month(month) == days


def test_modified_z_flags_one_jump():
    scores = modified_z([0.01, -0.02, 0.0, 0.015, -0.01, 0.5])
    assert abs(scores[-1]) > 3.5
    assert np.all(np.abs(scores[:-1]) < 3.5)


def test_modified_z_falls_back_when_mad_is_zero():
    scores = modified_z([0.0, 0.0, 0.0, 0.0, 1.0])
    assert scores[-1] > 0 and np.all(scores[:-1] == 0)
    assert np.all(modified_z([2.0, 2.0, 2.0]) == 0)


@pytest.mark.parametrize('value, expected', [
    (-3.0, 'stable'), (-1.0, 'stable'), (-4.0, 'stable'),
    (-0.5, 'direction holds, size differs'),
    (-9.0, 'direction holds, size differs'),
    (1.0, 'direction reverses'),
    (float('nan'), 'not measurable')])
def test_verdict_uses_the_half_to_double_band(value, expected):
    assert config.STABLE_RATIO == (0.5, 2)
    assert verdict(-2.0, value) == expected


def test_verdict_with_no_baseline_change():
    assert verdict(0.0, 1.0) == 'no change in baseline'


@pytest.mark.parametrize('rank, label', [
    (1, '1–100'), (100, '1–100'), (101, '101–1,000'),
    (10_000, '1,001–10,000'), (10_001, config.REST_COHORT)])
def test_assign_cohort_boundaries(rank, label):
    assert assign_cohort(rank) == label


def test_matched_months_keep_calendar_months_in_both_years():
    months = ['2018-01', '2018-03', '2018-08', '2025-01', '2025-03',
              '2025-04', '2019-01']
    early, late = matched_months(months, 2018, 2025)
    assert early == ['2018-01', '2018-03']
    assert late == ['2025-01', '2025-03']
