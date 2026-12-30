"""Unit tests for BH/NS binary splitting in ResolvedCluster and ResolvedClusterDiffRedden."""

import sys
from types import SimpleNamespace
from unittest.mock import patch
import warnings

import numpy as np
import pytest
import astropy.units as u
from astropy.table import Table
from synphot.models import Empirical1D
from synphot.spectrum import SourceSpectrum

from spisea import atmospheres, ifmr
from spisea.imf import imf, multiplicity


def _synthetic_vega_atmosphere(metallicity=0, temperature=9550, gravity=3.95, rebin=False):
    """Lightweight Vega-like spectrum covering 995-100200 AA for offline tests."""
    wave = np.geomspace(900.0, 110000.0, 400) * u.AA
    # Smooth power-law continuum with positive flux everywhere across optical/IR filters.
    flux = (wave.value / 5500.0) ** -3.0 * 1e-9
    return SourceSpectrum(Empirical1D, points=wave, lookup_table=flux)


def _import_synthetic():
    """Import spisea.synthetic natively if CDBS is available, else stub Vega import."""
    if 'spisea.synthetic' in sys.modules:
        return sys.modules['spisea.synthetic']
    try:
        from spisea import synthetic as syn
        return syn
    except Exception:
        with patch.object(
            atmospheres,
            'get_kurucz_atmosphere',
            side_effect=_synthetic_vega_atmosphere,
        ):
            from spisea import synthetic as syn
            return syn


syn = _import_synthetic()


def _make_mock_iso(filters=('m_bessell_V', 'm_bessell_I'), max_iso_mass=8.0, metallicity=0.0):
    """Construct a synthetic isochrone object compatible with ResolvedCluster."""
    masses = np.linspace(0.1, max_iso_mass, 80)
    points = Table()
    points['mass'] = masses
    points['Teff'] = 3000.0 + 2500.0 * masses
    points['L'] = masses ** 3.5
    points['logg'] = np.clip(5.0 - 0.15 * masses, 3.0, 5.0)
    points['isWR'] = np.zeros(len(masses), dtype=float)
    points['mass_current'] = 0.98 * masses
    points['phase'] = np.zeros(len(masses), dtype=float)
    for idx, filt in enumerate(filters):
        points[filt] = 14.0 + 0.5 * idx - 3.0 * np.log10(masses)
    points.meta['REDLAW'] = 'N09'
    points.meta['AKS'] = 0.5

    return SimpleNamespace(
        points=points,
        metallicity=metallicity,
        filters=list(filters),
        external_evol=False,
    )


class _DeterministicIFMR(ifmr.IFMR):
    """Deterministic IFMR mapping ZAMS masses to WD (101), NS (102), and BH (103)."""

    def generate_death_mass(self, mass_array):
        mass_array = np.asarray(mass_array, dtype=float)
        rem_mass = np.full(len(mass_array), -99.0, dtype=float)
        rem_code = np.full(len(mass_array), -1.0, dtype=float)

        wd = (mass_array >= 5.0) & (mass_array < 9.0)
        ns = (mass_array >= 9.0) & (mass_array < 20.0)
        bh = (mass_array >= 20.0) & (mass_array <= 150.0)

        rem_mass[wd] = 0.109 * mass_array[wd] + 0.394
        rem_code[wd] = 101.0

        rem_mass[ns] = 1.4
        rem_code[ns] = 102.0

        rem_mass[bh] = 0.25 * mass_array[bh] + 3.0
        rem_code[bh] = 103.0

        return np.vstack([rem_mass, rem_code])


class _FixedIMF:
    """Minimal deterministic IMF returning explicit primaries and masked companions."""

    def __init__(self, masses, comp_rows, make_multiples=True, resolved=False):
        self._masses = np.asarray(masses, dtype=float)
        self.make_multiples = make_multiples
        self._multi_props = (
            multiplicity.MultiplicityResolvedDK()
            if (make_multiples and resolved)
            else (multiplicity.MultiplicityUnresolved() if make_multiples else None)
        )
        self.rng = np.random.default_rng(0)

        n_sys = len(self._masses)
        if not make_multiples:
            self._is_multi = np.zeros(n_sys, dtype=bool)
            self._comp_mass = np.ma.masked_all((n_sys, 0), dtype=float)
            self._sys_mass = self._masses.copy()
        else:
            max_comp = max((len(r) for r in comp_rows), default=0)
            comp_arr = np.ma.masked_all((n_sys, max_comp), dtype=float)
            is_multi = np.zeros(n_sys, dtype=bool)
            sys_mass = self._masses.copy()
            for i, row in enumerate(comp_rows):
                if len(row) > 0:
                    is_multi[i] = True
                    comp_arr[i, : len(row)] = row
                    sys_mass[i] += np.sum(row)
            self._is_multi = is_multi
            self._comp_mass = comp_arr
            self._sys_mass = sys_mass

    def generate_cluster(self, totalMass):
        return (
            self._masses.copy(),
            self._is_multi.copy(),
            self._comp_mass.copy(),
            self._sys_mass.copy(),
        )


def _make_top_heavy_imf(multi_obj, seed=123):
    """Top-heavy IMF producing abundant BH, NS, WD, and MS binaries in a fast CPU test."""
    mass_limits = np.array([0.5, 5.0, 100.0])
    powers = np.array([-1.2, -1.5])
    return imf.IMF_broken_powerlaw(mass_limits, powers, multiplicity=multi_obj, seed=seed)


def _assert_tables_equal(t1, t2):
    assert t1.colnames == t2.colnames
    assert len(t1) == len(t2)
    for col in t1.colnames:
        np.testing.assert_array_equal(np.asarray(t1[col]), np.asarray(t2[col]))


def _total_flux(table, filt):
    mags = np.asarray(table[filt], dtype=float)
    finite = np.isfinite(mags)
    return float(np.sum(10.0 ** (-0.4 * mags[finite])))


def test_backward_compatibility_default_zero_and_none():
    """Default, 0.0, and None splitting fractions produce bit-for-bit identical outputs."""
    iso = _make_mock_iso(max_iso_mass=5.0)
    my_ifmr = _DeterministicIFMR()

    def build(cls, **kwargs):
        multi = multiplicity.MultiplicityResolvedDK()
        my_imf = _make_top_heavy_imf(multi, seed=42)
        if cls is syn.ResolvedCluster:
            return cls(iso, my_imf, 4000.0, ifmr=my_ifmr, verbose=False, seed=99, **kwargs)
        return cls(iso, my_imf, 4000.0, deltaAKs=0.1, ifmr=my_ifmr, verbose=False, seed=99, **kwargs)

    for cls in (syn.ResolvedCluster, syn.ResolvedClusterDiffRedden):
        base = build(cls)
        zero = build(cls, bh_split_frac=0.0, ns_split_frac=0.0)
        none_val = build(cls, bh_split_frac=None, ns_split_frac=None)

        _assert_tables_equal(base.star_systems, zero.star_systems)
        _assert_tables_equal(base.companions, zero.companions)
        _assert_tables_equal(base.star_systems, none_val.star_systems)
        _assert_tables_equal(base.companions, none_val.companions)


def test_bh_only_and_ns_only_full_split():
    """Full splitting targets only the requested remnant type and preserves all other systems."""
    iso = _make_mock_iso(max_iso_mass=5.0)

    def build(**kwargs):
        multi = multiplicity.MultiplicityResolvedDK()
        my_imf = _make_top_heavy_imf(multi, seed=17)
        my_ifmr = ifmr.IFMR_Raithel18(seed=17)
        return syn.ResolvedCluster(
            iso, my_imf, 8000.0, ifmr=my_ifmr, verbose=False, seed=31, **kwargs
        )

    base = build()
    bh_multi_base = (base.star_systems['phase'] == 103) & base.star_systems['isMultiple']
    ns_multi_base = (base.star_systems['phase'] == 102) & base.star_systems['isMultiple']
    wd_multi_base = (base.star_systems['phase'] == 101) & base.star_systems['isMultiple']
    ms_multi_base = (base.star_systems['phase'] < 100) & base.star_systems['isMultiple']

    assert np.sum(bh_multi_base) > 5
    assert np.sum(ns_multi_base) > 5
    assert np.sum(wd_multi_base) > 0
    assert np.sum(ms_multi_base) > 5

    # Split BH binaries only.
    bh_split = build(bh_split_frac=1.0, ns_split_frac=0.0, keep_split_companions=False)
    ss = bh_split.star_systems
    comp = bh_split.companions

    assert len(ss) == len(base.star_systems)
    assert np.sum((ss['phase'] == 103) & ss['isMultiple']) == 0
    assert np.sum((ss['phase'] == 103) & (ss['N_companions'] > 0)) == 0
    assert len(comp) == int(np.sum(ss['N_companions']))
    assert not np.any(ss['phase'][comp['system_idx']] == 103)

    # Split BH primaries look like single dark BHs.
    assert np.all(~ss['isMultiple'][bh_multi_base])
    assert np.all(ss['N_companions'][bh_multi_base] == 0)
    np.testing.assert_allclose(ss['systemMass'][bh_multi_base], ss['mass'][bh_multi_base])
    np.testing.assert_allclose(
        ss['mass_current'][bh_multi_base],
        base.star_systems['mass_current'][bh_multi_base],
    )
    for filt in bh_split.filt_names:
        assert np.all(np.isnan(ss[filt][bh_multi_base]))

    # Non-BH systems (NS, WD, MS) remain untouched.
    non_bh = base.star_systems['phase'] != 103
    _assert_tables_equal(ss[non_bh], base.star_systems[non_bh])

    # Split NS binaries only.
    ns_split = build(bh_split_frac=0.0, ns_split_frac=1.0, keep_split_companions=False)
    ss_ns = ns_split.star_systems
    comp_ns = ns_split.companions

    assert np.sum((ss_ns['phase'] == 102) & ss_ns['isMultiple']) == 0
    assert np.sum((ss_ns['phase'] == 102) & (ss_ns['N_companions'] > 0)) == 0
    assert len(comp_ns) == int(np.sum(ss_ns['N_companions']))
    assert not np.any(ss_ns['phase'][comp_ns['system_idx']] == 102)

    assert np.all(~ss_ns['isMultiple'][ns_multi_base])
    assert np.all(ss_ns['N_companions'][ns_multi_base] == 0)
    np.testing.assert_allclose(ss_ns['systemMass'][ns_multi_base], ss_ns['mass'][ns_multi_base])
    for filt in ns_split.filt_names:
        assert np.all(np.isnan(ss_ns[filt][ns_multi_base]))

    non_ns = base.star_systems['phase'] != 102
    _assert_tables_equal(ss_ns[non_ns], base.star_systems[non_ns])


@pytest.mark.parametrize(
    'bh_frac, ns_frac',
    [
        (0.5, 0.0),
        (0.0, 0.5),
        (0.9, 0.9),
        (0.25, 0.75),
    ],
)
def test_partial_splitting_fractions_and_seed_determinism(bh_frac, ns_frac):
    """Fractional splitting matches rounded target counts and is deterministic under seed."""
    iso = _make_mock_iso(max_iso_mass=5.0)
    my_ifmr = _DeterministicIFMR()

    def build(seed, **kwargs):
        multi = multiplicity.MultiplicityResolvedDK()
        my_imf = _make_top_heavy_imf(multi, seed=55)
        return syn.ResolvedCluster(
            iso, my_imf, 8000.0, ifmr=my_ifmr, verbose=False, seed=seed, **kwargs
        )

    base = build(seed=10)
    n_bh_base = int(np.sum((base.star_systems['phase'] == 103) & (base.star_systems['N_companions'] > 0)))
    n_ns_base = int(np.sum((base.star_systems['phase'] == 102) & (base.star_systems['N_companions'] > 0)))
    assert n_bh_base >= 15
    assert n_ns_base >= 15

    c1 = build(seed=777, bh_split_frac=bh_frac, ns_split_frac=ns_frac)
    c2 = build(seed=777, bh_split_frac=bh_frac, ns_split_frac=ns_frac)
    _assert_tables_equal(c1.star_systems, c2.star_systems)
    _assert_tables_equal(c1.companions, c2.companions)

    n_bh_rem = int(np.sum((c1.star_systems['phase'] == 103) & (c1.star_systems['N_companions'] > 0)))
    n_ns_rem = int(np.sum((c1.star_systems['phase'] == 102) & (c1.star_systems['N_companions'] > 0)))
    assert n_bh_rem == n_bh_base - int(np.round(n_bh_base * bh_frac))
    assert n_ns_rem == n_ns_base - int(np.round(n_ns_base * ns_frac))
    assert len(c1.companions) == int(np.sum(c1.star_systems['N_companions']))

    # Different cluster seed picks a different random subset when partially splitting.
    c3 = build(seed=888, bh_split_frac=bh_frac, ns_split_frac=ns_frac)
    assert not np.array_equal(c1.star_systems['isMultiple'], c3.star_systems['isMultiple'])


@pytest.mark.parametrize(
    'multi_cls',
    [
        multiplicity.MultiplicityResolvedDK,
        multiplicity.MultiplicityResolvedOffner2023,
        multiplicity.MultiplicityUnresolved,
    ],
)
def test_keep_split_companions_conserves_counts_mass_and_flux(multi_cls):
    """keep_split_companions=True promotes detached companions cleanly across all multiplicity classes."""
    iso = _make_mock_iso(max_iso_mass=5.0)
    my_ifmr = _DeterministicIFMR()

    def build(**kwargs):
        multi = multi_cls()
        my_imf = _make_top_heavy_imf(multi, seed=23)
        return syn.ResolvedCluster(
            iso, my_imf, 6000.0, ifmr=my_ifmr, verbose=False, seed=45, **kwargs
        )

    base = build()
    split_drop = build(bh_split_frac=0.8, ns_split_frac=0.7, keep_split_companions=False)
    split_keep = build(bh_split_frac=0.8, ns_split_frac=0.7, keep_split_companions=True)

    n_orig = len(base.star_systems)
    n_detached = len(base.companions) - len(split_keep.companions)
    assert n_detached > 0

    # Companion tables are identical between keep=False and keep=True.
    _assert_tables_equal(split_drop.companions, split_keep.companions)
    assert len(split_keep.companions) == int(np.sum(split_keep.star_systems['N_companions']))

    # Object count, total initial systemMass, total mass_current, and total cluster flux are conserved.
    assert len(split_keep.star_systems) == n_orig + n_detached
    assert (
        len(split_keep.star_systems) + len(split_keep.companions)
        == len(base.star_systems) + len(base.companions)
    )
    np.testing.assert_allclose(
        np.sum(split_keep.star_systems['systemMass']),
        np.sum(base.star_systems['systemMass']),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.nansum(split_keep.star_systems['mass_current'])
        + np.nansum(split_keep.companions['mass_current']),
        np.nansum(base.star_systems['mass_current'])
        + np.nansum(base.companions['mass_current']),
        rtol=1e-12,
    )
    for filt in base.filt_names:
        # Promoted companions preserve exact flux of the detached companions.
        detached_mask = np.isin(
            base.companions['system_idx'],
            np.where(base.star_systems['isMultiple'] & (~split_drop.star_systems['isMultiple']))[0],
        )
        np.testing.assert_allclose(
            _total_flux(split_keep.star_systems[n_orig:], filt),
            _total_flux(base.companions[detached_mask], filt),
            rtol=1e-12,
        )

    # For binary-only populations (CSF_max=1, companion_max=True), total cluster
    # star_systems flux is conserved exactly when keep_split_companions=True.
    multi_bin = multi_cls(CSF_max=1, companion_max=True)
    base_bin = syn.ResolvedCluster(
        iso, _make_top_heavy_imf(multi_bin, seed=23), 6000.0,
        ifmr=my_ifmr, verbose=False, seed=45,
    )
    multi_bin_2 = multi_cls(CSF_max=1, companion_max=True)
    keep_bin = syn.ResolvedCluster(
        iso, _make_top_heavy_imf(multi_bin_2, seed=23), 6000.0,
        ifmr=my_ifmr, verbose=False, seed=45,
        bh_split_frac=0.8, ns_split_frac=0.7, keep_split_companions=True,
    )
    for filt in base_bin.filt_names:
        np.testing.assert_allclose(
            _total_flux(keep_bin.star_systems, filt),
            _total_flux(base_bin.star_systems, filt),
            rtol=1e-12,
        )

    # Promoted rows sit at the tail as valid single systems with exact original star_systems schema.
    promoted = split_keep.star_systems[n_orig:]
    assert split_keep.star_systems.colnames == base.star_systems.colnames
    assert np.all(~promoted['isMultiple'])
    assert np.all(promoted['N_companions'] == 0)
    np.testing.assert_allclose(promoted['systemMass'], promoted['mass'])
    detached_rows = base.companions[
        np.isin(
            base.companions['system_idx'],
            np.where(base.star_systems['isMultiple'] & (~split_drop.star_systems['isMultiple']))[0],
        )
    ]
    for col in ('mass', 'Teff', 'L', 'logg', 'mass_current', 'phase', 'isWR', 'metallicity', *base.filt_names):
        np.testing.assert_array_equal(np.asarray(promoted[col]), np.asarray(detached_rows[col]))

    # Unsplit original primaries match split_drop identically.
    _assert_tables_equal(split_keep.star_systems[:n_orig], split_drop.star_systems)


def test_resolved_cluster_diff_redden_parity_and_reddening_alignment():
    """ResolvedClusterDiffRedden forwards splitting kwargs and aligns differential reddening."""
    iso = _make_mock_iso(max_iso_mass=5.0)
    my_ifmr = _DeterministicIFMR()

    def build(seed=101, **kwargs):
        multi = multiplicity.MultiplicityResolvedDK()
        my_imf = _make_top_heavy_imf(multi, seed=88)
        return syn.ResolvedClusterDiffRedden(
            iso,
            my_imf,
            5000.0,
            deltaAKs=0.15,
            ifmr=my_ifmr,
            verbose=False,
            seed=seed,
            **kwargs,
        )

    for keep in (False, True):
        c1 = build(seed=101, bh_split_frac=0.9, ns_split_frac=0.8, keep_split_companions=keep)
        c2 = build(seed=101, bh_split_frac=0.9, ns_split_frac=0.8, keep_split_companions=keep)
        _assert_tables_equal(c1.star_systems, c2.star_systems)
        _assert_tables_equal(c1.companions, c2.companions)

        assert 'AKs_f' in c1.star_systems.colnames
        assert np.all(np.isfinite(c1.star_systems['AKs_f']))
        assert len(c1.companions) == int(np.sum(c1.star_systems['N_companions']))

        # Single BHs/NSs remain NaN in photometry after differential reddening.
        single_bh_ns = (
            np.isin(c1.star_systems['phase'], [102, 103]) & (~c1.star_systems['isMultiple'])
        )
        assert np.any(single_bh_ns)
        for filt in c1.filt_names:
            assert np.all(np.isnan(c1.star_systems[filt][single_bh_ns]))

    # Compare companion photometry perturbation against unreddened baseline:
    # remaining companions must share their parent system's AKs_f shift.
    c_no_red = syn.ResolvedCluster(
        iso,
        _make_top_heavy_imf(multiplicity.MultiplicityResolvedDK(), seed=88),
        5000.0,
        ifmr=my_ifmr,
        verbose=False,
        seed=101,
        bh_split_frac=0.9,
        ns_split_frac=0.8,
        keep_split_companions=True,
    )
    c_red = build(seed=101, bh_split_frac=0.9, ns_split_frac=0.8, keep_split_companions=True)
    assert len(c_red.star_systems) == len(c_no_red.star_systems)
    assert len(c_red.companions) == len(c_no_red.companions)

    # Check companion shift scales proportionally with parent (AKs_f - AKS).
    luminous_comp = np.isfinite(c_no_red.companions['m_bessell_V'])
    assert np.any(luminous_comp)
    parent_delta_aks = (
        c_red.star_systems['AKs_f'][c_red.companions['system_idx'][luminous_comp]]
        - iso.points.meta['AKS']
    )
    comp_delta_v = (
        c_red.companions['m_bessell_V'][luminous_comp]
        - c_no_red.companions['m_bessell_V'][luminous_comp]
    )
    nonzero = np.abs(parent_delta_aks) > 1e-6
    ratios = comp_delta_v[nonzero] / parent_delta_aks[nonzero]
    np.testing.assert_allclose(ratios, ratios[0], rtol=1e-6)


def test_edge_cases_double_compact_triples_and_empty_populations():
    """Verify BH+BH, BH+NS, NS+BH, BH triples, WD untouched, 0 BH/NS, 0 binaries, and emptying companions."""
    iso = _make_mock_iso(max_iso_mass=5.0)
    my_ifmr = _DeterministicIFMR()

    # Systems:
    # 0: BH (30) + BH (25)                [double BH]
    # 1: BH (28) + NS (12) + MS (2.0)     [BH triple: compact + stellar companions]
    # 2: BH (24) + WD (6.0)               [BH + WD]
    # 3: NS (15) + BH (22)                [NS primary + BH companion]
    # 4: NS (14) + MS (1.5) + MS (1.0)    [NS triple]
    # 5: WD (6.5) + MS (1.2)              [WD binary: must never split]
    # 6: MS (2.5) + MS (1.1)              [MS binary: must never split]
    # 7: single BH (35)                   [already single]
    prim_masses = [30.0, 28.0, 24.0, 15.0, 14.0, 6.5, 2.5, 35.0]
    comp_rows = [[25.0], [12.0, 2.0], [6.0], [22.0], [1.5, 1.0], [1.2], [1.1], []]

    # Case A: split BH primaries only, keep_split_companions=True.
    imf_a = _FixedIMF(prim_masses, comp_rows, make_multiples=True, resolved=True)
    c_bh = syn.ResolvedCluster(
        iso, imf_a, 100.0, ifmr=my_ifmr, verbose=False, seed=1,
        bh_split_frac=1.0, ns_split_frac=0.0, keep_split_companions=True,
    )
    ss = c_bh.star_systems
    comp = c_bh.companions

    # Systems 0, 1, 2 were split (detaching 1 + 2 + 1 = 4 companions -> appended as rows 8..11).
    assert len(ss) == 8 + 4
    assert len(comp) == 5  # Remaining: sys 3 (1), sys 4 (2), sys 5 (1), sys 6 (1)
    assert len(comp) == int(np.sum(ss['N_companions']))
    assert np.all(~ss['isMultiple'][:3])
    assert np.all(ss['N_companions'][:3] == 0)
    np.testing.assert_allclose(ss['systemMass'][:3], [30.0, 28.0, 24.0])
    assert np.all(np.isnan(ss['m_bessell_V'][:3]))

    # Systems 3, 4 (NS), 5 (WD), 6 (MS) untouched.
    assert np.all(ss['isMultiple'][3:7])
    np.testing.assert_array_equal(ss['N_companions'][3:7], [1, 2, 1, 1])

    # Promoted companions: BH(25), NS(12), MS(2.0), WD(6.0).
    promoted = ss[8:]
    np.testing.assert_array_equal(promoted['phase'], [103.0, 102.0, 0.0, 101.0])
    np.testing.assert_allclose(promoted['mass'], [25.0, 12.0, 2.0, 6.0])
    np.testing.assert_allclose(promoted['systemMass'], [25.0, 12.0, 2.0, 6.0])
    assert np.all(np.isnan(promoted['m_bessell_V'][[0, 1, 3]]))
    assert np.isfinite(promoted['m_bessell_V'][2])

    # Case B: split NS primaries only, keep_split_companions=False.
    imf_b = _FixedIMF(prim_masses, comp_rows, make_multiples=True, resolved=False)
    c_ns = syn.ResolvedCluster(
        iso, imf_b, 100.0, ifmr=my_ifmr, verbose=False, seed=1,
        bh_split_frac=0.0, ns_split_frac=1.0, keep_split_companions=False,
    )
    assert len(c_ns.star_systems) == 8
    assert np.all(c_ns.star_systems['isMultiple'][:3])  # BH primaries untouched
    assert np.all(~c_ns.star_systems['isMultiple'][3:5])  # NS primaries (incl. NS+BH) split
    assert np.all(c_ns.star_systems['isMultiple'][5:7])  # WD & MS untouched
    assert len(c_ns.companions) == int(np.sum(c_ns.star_systems['N_companions'])) == 6

    # Case C: splitting empties the companions table completely (only BH binaries present).
    imf_only_bh = _FixedIMF([30.0, 40.0], [[2.0], [1.5, 1.0]], make_multiples=True, resolved=True)
    c_empty_comp = syn.ResolvedCluster(
        iso, imf_only_bh, 100.0, ifmr=my_ifmr, verbose=False, seed=1,
        bh_split_frac=1.0, ns_split_frac=0.0, keep_split_companions=False,
    )
    assert len(c_empty_comp.companions) == 0
    assert int(np.sum(c_empty_comp.star_systems['N_companions'])) == 0

    # Case D: zero BH/NS (ifmr=None), zero binaries (make_multiples=False), and zero companions drawn.
    imf_ms = _FixedIMF([1.0, 2.0, 3.0], [[0.5], [], [1.0]], make_multiples=True, resolved=False)
    c_no_rem = syn.ResolvedCluster(
        iso, imf_ms, 10.0, ifmr=None, verbose=False, seed=1,
        bh_split_frac=0.9, ns_split_frac=0.9,
    )
    assert len(c_no_rem.companions) == 2

    imf_singles = _FixedIMF([30.0, 15.0, 2.0], [[], [], []], make_multiples=False)
    c_no_mult = syn.ResolvedCluster(
        iso, imf_singles, 50.0, ifmr=my_ifmr, verbose=False, seed=1,
        bh_split_frac=0.9, ns_split_frac=0.9,
    )
    assert not hasattr(c_no_mult, 'companions')
    assert len(c_no_mult.star_systems) == 3

    imf_zero_comps = _FixedIMF([30.0, 15.0], [[], []], make_multiples=True, resolved=True)
    c_zero_comps = syn.ResolvedCluster(
        iso, imf_zero_comps, 50.0, ifmr=my_ifmr, verbose=False, seed=1,
        bh_split_frac=0.9, ns_split_frac=0.9,
    )
    assert len(c_zero_comps.companions) == 0


def test_external_evol_warns_and_ignores_split_fractions():
    """External evolution models (e.g., COSMIC) warn and skip artificial BH/NS splitting."""
    class StopAfterGuard(Exception):
        pass

    ext_iso = SimpleNamespace(
        evo_model=SimpleNamespace(no_higher_order_multiples=True),
        external_evol=True,
        filters=[],
        metallicity=0.0,
        points=Table({'Teff': [5000.0], 'logg': [4.5], 'metallicity': [0.0]}),
    )
    binaries = multiplicity.MultiplicityUnresolved(CSF_max=1, companion_max=True)
    my_imf = imf.IMF_broken_powerlaw(
        np.array([0.1, 0.5, 10.0]), np.array([-1.3, -2.3]), multiplicity=binaries, seed=1
    )

    with patch.object(
        syn.ResolvedCluster, '_make_star_systems_table_initial', side_effect=StopAfterGuard
    ):
        with pytest.warns(UserWarning, match='bh_split_frac and ns_split_frac will be ignored'):
            with pytest.raises(StopAfterGuard):
                syn.ResolvedCluster(
                    ext_iso, my_imf, 20.0, verbose=False, bh_split_frac=0.9
                )

        # Default 0.0 emits no splitting warning.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with pytest.raises(StopAfterGuard):
                syn.ResolvedCluster(ext_iso, my_imf, 20.0, verbose=False)
        assert not [w for w in caught if 'bh_split_frac' in str(w.message)]


@pytest.mark.parametrize('bad_val', [-0.01, -1.0, 1.01, 2.0, np.nan, np.inf, -np.inf])
def test_invalid_split_fraction_values_raise(bad_val):
    """Out-of-range or non-finite splitting fractions raise ValueError."""
    iso = _make_mock_iso()
    my_imf = _FixedIMF([1.0], [[]], make_multiples=False)

    with pytest.raises(ValueError, match='bh_split_frac'):
        syn.ResolvedCluster(iso, my_imf, 10.0, verbose=False, bh_split_frac=bad_val)
    with pytest.raises(ValueError, match='ns_split_frac'):
        syn.ResolvedCluster(iso, my_imf, 10.0, verbose=False, ns_split_frac=bad_val)
    with pytest.raises(ValueError, match='bh_split_frac'):
        syn.ResolvedClusterDiffRedden(
            iso, my_imf, 10.0, deltaAKs=0.1, verbose=False, bh_split_frac=bad_val
        )


@pytest.mark.parametrize('bad_val', [True, False, '0.5'])
def test_invalid_split_fraction_types_raise(bad_val):
    """Boolean or non-numeric splitting fractions raise TypeError."""
    iso = _make_mock_iso()
    my_imf = _FixedIMF([1.0], [[]], make_multiples=False)

    with pytest.raises(TypeError, match='bh_split_frac'):
        syn.ResolvedCluster(iso, my_imf, 10.0, verbose=False, bh_split_frac=bad_val)
    with pytest.raises(TypeError, match='ns_split_frac'):
        syn.ResolvedCluster(iso, my_imf, 10.0, verbose=False, ns_split_frac=bad_val)


@pytest.mark.parametrize('bad_keep', ['yes', 1, None])
def test_invalid_keep_split_companions_raises(bad_keep):
    """Non-boolean keep_split_companions raises TypeError."""
    iso = _make_mock_iso()
    my_imf = _FixedIMF([1.0], [[]], make_multiples=False)

    with pytest.raises(TypeError, match='keep_split_companions'):
        syn.ResolvedCluster(iso, my_imf, 10.0, verbose=False, keep_split_companions=bad_keep)


def test_numpy_and_integer_scalar_fractions_and_verbose_seed():
    """Integer and NumPy real scalars are accepted, and default verbose=True seed is deterministic."""
    iso = _make_mock_iso(max_iso_mass=5.0)
    my_ifmr = _DeterministicIFMR()

    imf_1 = _FixedIMF([30.0, 25.0, 15.0, 14.0], [[2.0], [1.5], [1.0], [0.8]], make_multiples=True)
    c_int = syn.ResolvedCluster(
        iso, imf_1, 100.0, ifmr=my_ifmr, verbose=False, seed=7,
        bh_split_frac=1, ns_split_frac=np.int64(0),
    )
    assert np.sum((c_int.star_systems['phase'] == 103) & c_int.star_systems['isMultiple']) == 0
    assert np.sum((c_int.star_systems['phase'] == 102) & c_int.star_systems['isMultiple']) == 2

    c_np = syn.ResolvedCluster(
        iso, imf_1, 100.0, ifmr=my_ifmr, verbose=False, seed=7,
        bh_split_frac=np.float64(0.5), ns_split_frac=np.float32(0.5),
    )
    assert np.sum((c_np.star_systems['phase'] == 103) & c_np.star_systems['isMultiple']) == 1
    assert np.sum((c_np.star_systems['phase'] == 102) & c_np.star_systems['isMultiple']) == 1

    # Default verbose=True with fixed seed produces identical clusters.
    multi1 = multiplicity.MultiplicityResolvedDK()
    multi2 = multiplicity.MultiplicityResolvedDK()
    imf_v1 = _make_top_heavy_imf(multi1, seed=0)
    imf_v2 = _make_top_heavy_imf(multi2, seed=999)
    with patch('builtins.print'):
        cv1 = syn.ResolvedCluster(
            iso, imf_v1, 3000.0, ifmr=my_ifmr, verbose=True, seed=1234,
            bh_split_frac=0.9, ns_split_frac=0.9, keep_split_companions=True,
        )
        cv2 = syn.ResolvedCluster(
            iso, imf_v2, 3000.0, ifmr=my_ifmr, verbose=True, seed=1234,
            bh_split_frac=0.9, ns_split_frac=0.9, keep_split_companions=True,
        )
    _assert_tables_equal(cv1.star_systems, cv2.star_systems)
    _assert_tables_equal(cv1.companions, cv2.companions)
