"""Tests for BH/NS binary splitting in ResolvedCluster and ResolvedClusterDiffRedden."""

import os
from types import SimpleNamespace
from unittest.mock import patch
import warnings

import numpy as np
import pytest
from astropy.table import Table

import spisea
from spisea import atmospheres, evolution, ifmr, reddening
from spisea import synthetic as syn
from spisea.imf import imf, multiplicity

spisea_path = os.path.dirname(spisea.__file__)


@pytest.fixture(scope='module')
def iso_old():
    """Shared old-cluster isochrone (reuses test_ifmr_multiplicity's cached FITS)."""
    return syn.IsochronePhot(
        logAge=9.7,
        AKs=0.0,
        distance=1000,
        evo_model=evolution.MergedPhillipsBaraffePisaEkstromParsec(),
        atm_func=atmospheres.get_merged_atmosphere_v1,
        red_law=reddening.RedLawNishiyama09(),
        filters=['nirc2,Kp', 'nirc2,H', 'nirc2,J'],
        mass_sampling=5,
        iso_dir=f'{spisea_path}/tests/isochrones',
        recomp=False,
    )


class _FixedIMF:
    """Minimal deterministic IMF for targeted multi-body edge-case tests."""

    def __init__(self, masses, comp_rows, multi_obj=None):
        self._masses = np.asarray(masses, dtype=float)
        self._multi_props = multi_obj
        self.make_multiples = multi_obj is not None
        self.rng = np.random.default_rng(0)

        n_sys = len(self._masses)
        if not self.make_multiples:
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


def _build_cluster(
    iso,
    cluster_mass=6000.0,
    multi_cls=multiplicity.MultiplicityResolvedDK,
    imf_seed=17,
    seed=31,
    deltaAKs=None,
    **multi_kwargs,
):
    """Build a small top-heavy ResolvedCluster (or DiffRedden) with abundant remnants."""
    multi = multi_cls(**multi_kwargs)
    my_imf = imf.IMF_broken_powerlaw(
        np.array([0.3, 5.0, 100.0]),
        np.array([-1.2, -1.5]),
        multiplicity=multi,
        seed=imf_seed,
    )
    my_ifmr = ifmr.IFMR_Raithel18(seed=imf_seed)
    if deltaAKs is None:
        return syn.ResolvedCluster(iso, my_imf, cluster_mass, ifmr=my_ifmr, verbose=False, seed=seed)
    return syn.ResolvedClusterDiffRedden(
        iso, my_imf, cluster_mass, deltaAKs=deltaAKs, ifmr=my_ifmr, verbose=False, seed=seed
    )


def _assert_tables_equal(t1, t2):
    assert t1.colnames == t2.colnames
    assert len(t1) == len(t2)
    for col in t1.colnames:
        np.testing.assert_array_equal(np.asarray(t1[col]), np.asarray(t2[col]))


def _total_flux(table, filt):
    mags = np.asarray(table[filt], dtype=float)
    finite = np.isfinite(mags)
    return float(np.sum(10.0 ** (-0.4 * mags[finite])))


@pytest.mark.slow
def test_default_no_split_backward_compatible(iso_old):
    """Default, 0.0, and None split fractions produce bit-for-bit identical clusters."""
    for deltaAKs in (None, 0.1):
        base = _build_cluster(iso_old, cluster_mass=4000.0, imf_seed=42, seed=99, deltaAKs=deltaAKs)
        zero = _build_cluster(
            iso_old, cluster_mass=4000.0, imf_seed=42, seed=99, deltaAKs=deltaAKs,
            bh_split_frac=0.0, ns_split_frac=0.0,
        )
        none_val = _build_cluster(
            iso_old, cluster_mass=4000.0, imf_seed=42, seed=99, deltaAKs=deltaAKs,
            bh_split_frac=None, ns_split_frac=None,
        )
        _assert_tables_equal(base.star_systems, zero.star_systems)
        _assert_tables_equal(base.companions, zero.companions)
        _assert_tables_equal(base.star_systems, none_val.star_systems)
        _assert_tables_equal(base.companions, none_val.companions)


@pytest.mark.slow
def test_bh_and_ns_full_split(iso_old):
    """Full splitting targets only the requested remnant phase and preserves all other systems."""
    base = _build_cluster(iso_old, cluster_mass=8000.0, imf_seed=17, seed=31)
    bh_multi = (base.star_systems['phase'] == 103) & base.star_systems['isMultiple']
    ns_multi = (base.star_systems['phase'] == 102) & base.star_systems['isMultiple']
    wd_multi = (base.star_systems['phase'] == 101) & base.star_systems['isMultiple']
    ms_multi = (base.star_systems['phase'] < 100) & base.star_systems['isMultiple']
    assert np.sum(bh_multi) > 5 and np.sum(ns_multi) > 5
    assert np.sum(wd_multi) > 5 and np.sum(ms_multi) > 5

    for phase_code, target_mask, split_kwargs in (
        (103, bh_multi, dict(bh_split_frac=1.0, ns_split_frac=0.0)),
        (102, ns_multi, dict(bh_split_frac=0.0, ns_split_frac=1.0)),
    ):
        split = _build_cluster(
            iso_old, cluster_mass=8000.0, imf_seed=17, seed=31,
            keep_split_companions=False, **split_kwargs,
        )
        ss, comp = split.star_systems, split.companions

        assert len(ss) == len(base.star_systems)
        assert np.sum((ss['phase'] == phase_code) & ss['isMultiple']) == 0
        assert np.sum((ss['phase'] == phase_code) & (ss['N_companions'] > 0)) == 0
        assert len(comp) == int(np.sum(ss['N_companions']))
        assert not np.any(ss['phase'][comp['system_idx']] == phase_code)

        # Split primaries become single dark compact objects.
        assert np.all(~ss['isMultiple'][target_mask])
        assert np.all(ss['N_companions'][target_mask] == 0)
        np.testing.assert_allclose(ss['systemMass'][target_mask], ss['mass'][target_mask])
        np.testing.assert_allclose(
            ss['mass_current'][target_mask], base.star_systems['mass_current'][target_mask]
        )
        for filt in split.filt_names:
            assert np.all(np.isnan(ss[filt][target_mask]))

        # All other systems (other remnant species, WDs, MS stars) are untouched.
        other = base.star_systems['phase'] != phase_code
        _assert_tables_equal(ss[other], base.star_systems[other])


@pytest.mark.slow
def test_partial_split_fractions_and_seed_determinism(iso_old):
    """Fractional splitting matches rounded target counts and is deterministic under seed."""
    bh_frac, ns_frac = 0.5, 0.75
    base = _build_cluster(iso_old, cluster_mass=8000.0, imf_seed=55, seed=10)
    n_bh_base = int(np.sum((base.star_systems['phase'] == 103) & (base.star_systems['N_companions'] > 0)))
    n_ns_base = int(np.sum((base.star_systems['phase'] == 102) & (base.star_systems['N_companions'] > 0)))
    assert n_bh_base >= 15 and n_ns_base >= 15

    c1 = _build_cluster(
        iso_old, cluster_mass=8000.0, imf_seed=55, seed=777,
        bh_split_frac=bh_frac, ns_split_frac=ns_frac,
    )
    c2 = _build_cluster(
        iso_old, cluster_mass=8000.0, imf_seed=55, seed=777,
        bh_split_frac=bh_frac, ns_split_frac=ns_frac,
    )
    _assert_tables_equal(c1.star_systems, c2.star_systems)
    _assert_tables_equal(c1.companions, c2.companions)

    n_bh_rem = int(np.sum((c1.star_systems['phase'] == 103) & (c1.star_systems['N_companions'] > 0)))
    n_ns_rem = int(np.sum((c1.star_systems['phase'] == 102) & (c1.star_systems['N_companions'] > 0)))
    assert n_bh_rem == n_bh_base - int(np.round(n_bh_base * bh_frac))
    assert n_ns_rem == n_ns_base - int(np.round(n_ns_base * ns_frac))
    assert len(c1.companions) == int(np.sum(c1.star_systems['N_companions']))

    c3 = _build_cluster(
        iso_old, cluster_mass=8000.0, imf_seed=55, seed=888,
        bh_split_frac=bh_frac, ns_split_frac=ns_frac,
    )
    assert not np.array_equal(c1.star_systems['isMultiple'], c3.star_systems['isMultiple'])


@pytest.mark.slow
@pytest.mark.parametrize(
    'multi_cls',
    [
        multiplicity.MultiplicityResolvedDK,
        multiplicity.MultiplicityResolvedOffner2023,
        multiplicity.MultiplicityUnresolved,
    ],
)
def test_keep_split_companions_conserves_counts_mass_and_flux(iso_old, multi_cls):
    """keep_split_companions=True conserves total counts, mass, and flux across multiplicity classes."""
    base = _build_cluster(iso_old, cluster_mass=6000.0, multi_cls=multi_cls, imf_seed=23, seed=45)
    split_drop = _build_cluster(
        iso_old, cluster_mass=6000.0, multi_cls=multi_cls, imf_seed=23, seed=45,
        bh_split_frac=0.8, ns_split_frac=0.7, keep_split_companions=False,
    )
    split_keep = _build_cluster(
        iso_old, cluster_mass=6000.0, multi_cls=multi_cls, imf_seed=23, seed=45,
        bh_split_frac=0.8, ns_split_frac=0.7, keep_split_companions=True,
    )

    n_orig = len(base.star_systems)
    n_detached = len(base.companions) - len(split_keep.companions)
    assert n_detached > 0

    _assert_tables_equal(split_drop.companions, split_keep.companions)
    _assert_tables_equal(split_keep.star_systems[:n_orig], split_drop.star_systems)
    assert len(split_keep.companions) == int(np.sum(split_keep.star_systems['N_companions']))

    # Total object count, initial systemMass, mass_current, and detached-companion flux are conserved.
    assert len(split_keep.star_systems) == n_orig + n_detached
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
    detached_mask = np.isin(
        base.companions['system_idx'],
        np.where(base.star_systems['isMultiple'] & (~split_drop.star_systems['isMultiple']))[0],
    )
    promoted = split_keep.star_systems[n_orig:]
    for filt in base.filt_names:
        np.testing.assert_allclose(
            _total_flux(promoted, filt),
            _total_flux(base.companions[detached_mask], filt),
            rtol=1e-12,
        )

    # Promoted tail rows match the detached companions and keep star_systems schema.
    assert split_keep.star_systems.colnames == base.star_systems.colnames
    assert np.all(~promoted['isMultiple'])
    assert np.all(promoted['N_companions'] == 0)
    np.testing.assert_allclose(promoted['systemMass'], promoted['mass'])
    for col in ('mass', 'Teff', 'L', 'logg', 'mass_current', 'phase', 'isWR', 'metallicity', *base.filt_names):
        np.testing.assert_array_equal(np.asarray(promoted[col]), np.asarray(base.companions[detached_mask][col]))


@pytest.mark.slow
def test_resolved_cluster_diff_redden_alignment(iso_old):
    """ResolvedClusterDiffRedden applies splitting and aligns differential reddening on companions."""
    for keep in (False, True):
        c1 = _build_cluster(
            iso_old, cluster_mass=5000.0, imf_seed=88, seed=101, deltaAKs=0.15,
            bh_split_frac=0.9, ns_split_frac=0.8, keep_split_companions=keep,
        )
        c2 = _build_cluster(
            iso_old, cluster_mass=5000.0, imf_seed=88, seed=101, deltaAKs=0.15,
            bh_split_frac=0.9, ns_split_frac=0.8, keep_split_companions=keep,
        )
        _assert_tables_equal(c1.star_systems, c2.star_systems)
        _assert_tables_equal(c1.companions, c2.companions)

        assert 'AKs_f' in c1.star_systems.colnames
        assert np.all(np.isfinite(c1.star_systems['AKs_f']))
        assert len(c1.companions) == int(np.sum(c1.star_systems['N_companions']))

        single_bh_ns = np.isin(c1.star_systems['phase'], [102, 103]) & (~c1.star_systems['isMultiple'])
        assert np.any(single_bh_ns)
        for filt in c1.filt_names:
            assert np.all(np.isnan(c1.star_systems[filt][single_bh_ns]))

    c_no_red = _build_cluster(
        iso_old, cluster_mass=5000.0, imf_seed=88, seed=101, deltaAKs=None,
        bh_split_frac=0.9, ns_split_frac=0.8, keep_split_companions=True,
    )
    c_red = _build_cluster(
        iso_old, cluster_mass=5000.0, imf_seed=88, seed=101, deltaAKs=0.15,
        bh_split_frac=0.9, ns_split_frac=0.8, keep_split_companions=True,
    )
    assert len(c_red.star_systems) == len(c_no_red.star_systems)
    assert len(c_red.companions) == len(c_no_red.companions)

    filt0 = c_no_red.filt_names[0]
    luminous = np.isfinite(c_no_red.companions[filt0])
    assert np.any(luminous)
    parent_d_aks = (
        c_red.star_systems['AKs_f'][c_red.companions['system_idx'][luminous]]
        - iso_old.points.meta['AKS']
    )
    comp_d_mag = c_red.companions[filt0][luminous] - c_no_red.companions[filt0][luminous]
    nonzero = np.abs(parent_d_aks) > 1e-6
    ratios = comp_d_mag[nonzero] / parent_d_aks[nonzero]
    np.testing.assert_allclose(ratios, ratios[0], rtol=1e-6)


@pytest.mark.slow
def test_edge_cases_double_compact_triples_and_empty(iso_old):
    """Verify BH+BH, BH triples, BH+WD, NS+BH, untouched WD/MS, empty companions, and ifmr/mult=None."""
    my_ifmr = ifmr.IFMR_Spera15()
    # Masses <= 0.9 Msun remain luminous MS stars on the logAge=9.7 isochrone;
    # under IFMR_Spera15: 6-6.5 -> WD (101), 12-15 -> NS (102), 22-35 -> BH (103).
    prim_masses = [30.0, 28.0, 24.0, 15.0, 14.0, 6.5, 0.9, 35.0]
    comp_rows = [[25.0], [12.0, 0.8], [6.0], [22.0], [0.7, 0.6], [0.5], [0.5], []]

    # Case A: split BH primaries only, keep_split_companions=True.
    imf_bh = _FixedIMF(
        prim_masses, comp_rows,
        multi_obj=multiplicity.MultiplicityResolvedDK(
            bh_split_frac=1.0, ns_split_frac=0.0, keep_split_companions=True
        ),
    )
    c_bh = syn.ResolvedCluster(iso_old, imf_bh, 100.0, ifmr=my_ifmr, verbose=False, seed=1)
    ss = c_bh.star_systems
    filt0 = c_bh.filt_names[0]
    assert len(ss) == 8 + 4
    assert len(c_bh.companions) == int(np.sum(ss['N_companions'])) == 5
    assert np.all(~ss['isMultiple'][:3]) and np.all(ss['N_companions'][:3] == 0)
    assert np.all(np.isnan(ss[filt0][:3]))
    assert np.all(ss['isMultiple'][3:7])
    np.testing.assert_array_equal(ss['N_companions'][3:7], [1, 2, 1, 1])

    promoted = ss[8:]
    np.testing.assert_array_equal(promoted['phase'][[0, 1, 3]], [103.0, 102.0, 101.0])
    assert promoted['phase'][2] < 100
    np.testing.assert_allclose(promoted['mass'], [25.0, 12.0, 0.8, 6.0])
    np.testing.assert_allclose(promoted['systemMass'], [25.0, 12.0, 0.8, 6.0])
    assert np.all(np.isnan(promoted[filt0][[0, 1, 3]]))
    assert np.isfinite(promoted[filt0][2])

    # Case B: split NS primaries only, keep_split_companions=False.
    imf_ns = _FixedIMF(
        prim_masses, comp_rows,
        multi_obj=multiplicity.MultiplicityUnresolved(
            bh_split_frac=0.0, ns_split_frac=1.0, keep_split_companions=False
        ),
    )
    c_ns = syn.ResolvedCluster(iso_old, imf_ns, 100.0, ifmr=my_ifmr, verbose=False, seed=1)
    assert len(c_ns.star_systems) == 8
    assert np.all(c_ns.star_systems['isMultiple'][:3])
    assert np.all(~c_ns.star_systems['isMultiple'][3:5])
    assert np.all(c_ns.star_systems['isMultiple'][5:7])
    assert len(c_ns.companions) == int(np.sum(c_ns.star_systems['N_companions'])) == 6

    # Case C: splitting empties companions completely.
    imf_only_bh = _FixedIMF(
        [30.0, 35.0], [[0.8], [0.7, 0.5]],
        multi_obj=multiplicity.MultiplicityResolvedDK(bh_split_frac=1.0),
    )
    c_empty = syn.ResolvedCluster(iso_old, imf_only_bh, 100.0, ifmr=my_ifmr, verbose=False, seed=1)
    assert len(c_empty.companions) == 0 and int(np.sum(c_empty.star_systems['N_companions'])) == 0

    # Case D: ifmr=None, multiplicity=None, and zero companions drawn.
    imf_ms = _FixedIMF(
        [0.6, 0.8, 0.9], [[0.5], [], [0.5]],
        multi_obj=multiplicity.MultiplicityUnresolved(bh_split_frac=0.9, ns_split_frac=0.9),
    )
    assert len(syn.ResolvedCluster(iso_old, imf_ms, 10.0, ifmr=None, verbose=False, seed=1).companions) == 2

    imf_single = _FixedIMF([30.0, 15.0, 0.8], [[], [], []], multi_obj=None)
    c_single = syn.ResolvedCluster(iso_old, imf_single, 50.0, ifmr=my_ifmr, verbose=False, seed=1)
    assert not hasattr(c_single, 'companions') and len(c_single.star_systems) == 3

    imf_zero = _FixedIMF(
        [30.0, 15.0], [[], []],
        multi_obj=multiplicity.MultiplicityResolvedDK(bh_split_frac=0.9, ns_split_frac=0.9),
    )
    assert len(syn.ResolvedCluster(iso_old, imf_zero, 50.0, ifmr=my_ifmr, verbose=False, seed=1).companions) == 0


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

    def make_imf(**multi_kwargs):
        binaries = multiplicity.MultiplicityUnresolved(
            CSF_max=1, companion_max=True, **multi_kwargs
        )
        return imf.IMF_broken_powerlaw(
            np.array([0.1, 0.5, 10.0]), np.array([-1.3, -2.3]), multiplicity=binaries, seed=1
        )

    with patch.object(
        syn.ResolvedCluster, '_make_star_systems_table_initial', side_effect=StopAfterGuard
    ):
        with pytest.warns(UserWarning, match='bh_split_frac and ns_split_frac will be ignored'):
            with pytest.raises(StopAfterGuard):
                syn.ResolvedCluster(ext_iso, make_imf(bh_split_frac=0.9), 20.0, verbose=False)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with pytest.raises(StopAfterGuard):
                syn.ResolvedCluster(ext_iso, make_imf(), 20.0, verbose=False)
        assert not [w for w in caught if 'bh_split_frac' in str(w.message)]
