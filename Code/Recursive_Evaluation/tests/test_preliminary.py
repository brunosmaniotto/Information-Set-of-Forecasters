"""The reader of preliminary reports and the forecast of the final reading."""

import numpy as np
import pandas as pd
import pytest

from Code.Recursive_Evaluation import preliminary as pre


def readings(text, month):
    found, _ = pre.parse_text(text, month)
    return (found["short"][0] if found["short"] else None, found["long"][0] if found["long"] else None)


@pytest.mark.parametrize("text, month, expected", [
    # the current reading comes first, other periods follow
    ("Sentiment rose. Year-ahead inflation expectations rose to 2.8% in early January, from 2.5% in December and 2.2% last January. "
     "Long term inflation expectations were 2.9% in early January, between last month's 2.7% and the 3.0% a year ago.", 1, (2.8, 2.9)),
    # "from X last month to Y this month": Y is the reading
    ("Confidence fell. Year-ahead inflation expectations ticked down from 3.7% last month to 3.5% this month. "
     "Long-run inflation expectations ticked down from 3.3% last month to 3.2%.", 12, (3.5, 3.2)),
    # the horizon follows the number, two horizons in one sentence
    ("Prices were a concern. Consumers expected inflation of 3.4% during the year ahead, and expected an annual inflation rate of 2.9% "
     "over the next five years.", 8, (3.4, 2.9)),
    # income figures and other years are not readings
    ("This was due to low inflation as the median expected increase in income was 1.7% in early December, between last month's 1.8% "
     "and last year's 1.6%. The median year-ahead inflation rate fell to 2.3% in early December, down from 2.4% in the prior three months.",
     12, (2.3, None)),
    # a month named with the current one is still the current reading
    ("Spending slowed. Long term inflation expectations were unchanged at 2.9% in August and September, and remained above last year's 2.7%.",
     9, (None, 2.9)),
    # a year ending in 5 next to "Year-ahead" is not "5 year"
    ("Chart 2015 2020 2025 Year-ahead inflation expectations soared from 2.8% last month to 3.3% this month.", 1, (3.3, None)),
    # a comparison after the number does not make it another period's
    ("Views changed. Both near and long-term inflation expectations jumped to 2.7% from last month's record lows of 2.4%.", 11, (None, 2.7)),
    # nothing stated
    ("Consumers continued to expect a low inflation rate and thus larger real income gains during the year ahead.", 9, (None, None)),
])
def test_readings_are_taken_for_the_current_month_and_the_right_horizon(text, month, expected):
    assert readings(text, month) == expected


def test_archive_page_lists_only_monthly_preliminary_reports():
    html = ('<a href="fetchdoc.php?docid=11">January Preliminary Results</a>'
            '<a href="fetchdoc.php?docid=12">January Final Results</a>'
            '<a href="fetchdoc.php?docid=13">Preliminary Estimates Versus Final Results</a>'
            '<a href="fetchdoc.php?docid=14"> March   Preliminary Results </a>')
    assert pre.entries_of(html, 2019) == [dict(year=2019, month=1, docid=11), dict(year=2019, month=3, docid=14)]


def test_forecast_of_the_final_moves_toward_the_prior_by_the_implied_weight():
    r, P, phi = 0.04, 0.01, 0.6
    gain = P / (P + r)
    forecast, weight = pre.combine(3.0, 2.5, gain, r, phi)
    K = P / (P + r / phi)
    assert weight == pytest.approx((1 - phi) * (1 - K))
    assert forecast == pytest.approx(3.0 + weight * (2.5 - 3.0))
    # no sampling error left to average out when the preliminary is the whole sample
    assert pre.combine(3.0, 2.5, gain, r, 1.0)[0] == pytest.approx(3.0)
    # a signal that moves a lot relative to the noise leaves the preliminary nearly alone
    assert pre.combine(3.0, 2.5, 0.999, r, phi)[1] < 0.01


def test_forecast_is_the_best_linear_one_in_a_simulated_survey():
    rng = np.random.default_rng(0)
    n, r, P, phi, prior = 200_000, 0.04, 0.02, 0.6, 3.0
    signal = prior + np.sqrt(P) * rng.standard_normal(n)
    first = signal + np.sqrt(r / phi) * rng.standard_normal(n)             # preliminary sample
    rest = signal + np.sqrt(r / (1 - phi)) * rng.standard_normal(n)        # the respondents who come after
    final = phi * first + (1 - phi) * rest
    forecast, weight = pre.combine(first, prior, P / (P + r), r, phi)
    best = np.polyfit(prior - first, final - first, 1)[0]
    assert weight == pytest.approx(best, abs=0.01)
    assert np.mean((final - forecast) ** 2) < np.mean((final - first) ** 2)


def test_release_day_is_the_first_date_of_the_reports_own_month():
    text = "Subject: Preliminary results from the March 1991 survey. March 15, 1991 The final results will be available on April 2nd."
    assert pre.release_day(text, 1991, 3) == 15
    assert np.isnan(pre.release_day("No date line here, only February 2, 2020.", 2020, 3))
