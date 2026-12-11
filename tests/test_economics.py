"""Tests for the price / obtainability lookup (needs isotopia_py/data/element_economics.csv)."""
from __future__ import annotations

import pytest

from isotopia_py import economics as E


def test_natural_element_all_regions():
    for region in E.REGIONS:
        mo = E.lookup(42, region=region)
        assert mo.symbol == "Mo" and mo.exact
        assert mo.price_usd_per_g and mo.price_usd_per_g > 0
        assert 0.0 <= mo.price_index <= 1.0
        assert mo.obtainability is None or 0.0 <= mo.obtainability <= 1.0


def test_isotope_row_and_fallback():
    u235 = E.lookup(92, 235, 0)
    assert u235.exact and u235.price_usd_per_g > E.lookup(92).price_usd_per_g
    mo95 = E.lookup(42, 95, 0)            # no Mo-95 row: falls back to natural Mo
    assert not mo95.exact and mo95.price_usd_per_g == E.lookup(42).price_usd_per_g


def test_hydrogen_and_key_isotope_rows():
    h = E.lookup(1)
    h1, d, t = E.lookup(1, 1, 0), E.lookup(1, 2, 0), E.lookup(1, 3, 0)
    assert h1.exact and h1.price_usd_per_g == h.price_usd_per_g     # natural H is 99.985% H-1
    assert d.exact and t.exact and h.price_usd_per_g < d.price_usd_per_g < t.price_usd_per_g
    for Z, A in [(2, 3), (3, 6), (3, 7), (5, 10), (6, 13), (7, 15), (8, 18), (20, 48), (28, 64),
                 (30, 68), (42, 98), (42, 100), (70, 176), (88, 226)]:
        for region in E.REGIONS:
            e = E.lookup(Z, A, 0, region)
            assert e.exact and e.price_usd_per_g > 0 and 0.0 <= e.price_index <= 1.0, (Z, A, region)
            assert e.price_source, (Z, A, region)


def test_isomer_row():
    tc99m = E.lookup(43, 99, 1)
    assert tc99m.exact and tc99m.price_usd_per_g > 1e6


def test_cost_and_bad_region():
    au = E.lookup(79)
    assert au.cost_usd(2.0) == pytest.approx(2.0 * au.price_usd_per_g)
    with pytest.raises(ValueError):
        E.lookup(79, region="mars")


def test_obtainability_is_import_reliance_only():
    """Obtainability = the region's import reliance / 100, nothing else."""
    for region in E.REGIONS:
        for Z in (6, 29, 31, 42, 79):
            e = E.lookup(Z, region=region)
            if e.obtainability is not None:
                assert e.obtainability == pytest.approx(e.import_reliance_pct / 100)
    assert E.lookup(31, region="us").obtainability == pytest.approx(1.0)   # Ga: 100% imported
    assert E.lookup(31, region="cn").obtainability == pytest.approx(0.0)   # Ga: China net exporter


def test_weight_factor():
    assert E.weight_factor(0.8, 0.5, 0.0, 0.0) == 1.0
    assert E.weight_factor(0.8, 0.5, 1.0, 0.0) == pytest.approx(0.2)
    assert E.weight_factor(0.8, 0.5, 0.5, 1.0) == pytest.approx(0.6 * 0.5)
    assert E.weight_factor(None, None, 1.0, 1.0) == 1.0      # missing data: not penalised
    with pytest.raises(ValueError):
        E.weight_factor(0.5, 0.5, 1.2, 0.0)


def test_describe_names_form_and_sources():
    c = E.lookup(6)                                          # default region: U.S.
    assert c.region == E.DEFAULT_REGION == "us"
    text = c.describe("C12")
    assert "anthracite coal" in text and "United States" in text and "source:" in text
    mo95 = E.lookup(42, 95, 0, "eu").describe("Mo95")
    assert "Europe" in mo95 and "natural-element price" in mo95 and mo95.startswith("Mo95")


# ---------------------------------------------------------------- input keywords

def _deck(*extra):
    from isotopia_py.inputdeck import checkkeyword, checkvalue, read_keywords, readinput
    from isotopia_py.state import State
    st = State()
    readinput(st, ["projectile p", "element Ni", "mass 64", "Ebeam 15.", *extra])
    checkkeyword(st)
    read_keywords(st)
    checkvalue(st)
    return st


def test_region_and_weight_keywords():
    st = _deck()
    assert (st.region, st.w_obtain, st.w_price, st.economics_given) == ("us", 0.0, 0.0, False)
    st = _deck("region EU", "wobtain 0.6", "wprice 0.4")
    assert (st.region, st.w_obtain, st.w_price, st.economics_given) == ("eu", 0.6, 0.4, True)


@pytest.mark.parametrize("bad", ["region ru", "wobtain 1.5", "wprice -0.2"])
def test_bad_region_or_weight_is_an_error(bad):
    from isotopia_py.state import IsotopiaError
    with pytest.raises(IsotopiaError):
        _deck(bad)
