"""Unit tests for cross-model z_solar conversion and comparison (Issue #153).

All tests run purely on CPU without requiring PYSYN_CDBS or SPISEA_MODELS grids.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.table import Table

from spisea import evolution


def _instantiate_all_real_models():
    """Instantiate every SPISEA evolution model that requires no disk grids."""
    return [
        evolution.COSMIC(),
        evolution.MergedSiessGenevaPadova(),
        evolution.Parsec(),
        evolution.Phillips2020(),
        evolution.Pisa(),
        evolution.Baraffe15(),
        evolution.MergedPhillipsBaraffePisaEkstromParsec(),
        evolution.MergedBaraffePisaEkstromParsec(),
        evolution.MergedPisaEkstromParsec(),
        evolution.MISTv1(version=1.2, synthpop_extension=False),
        evolution.Marley2021(),
        evolution.MergedFlameSkimmerRedDiamondbackMIST(),
        evolution.Ekstrom12(rot=True),
        evolution.Ekstrom12(rot=False),
    ]


class TestSolarMetallicityFamilies:
    """Verify all four z_solar families across SPISEA evolution subclasses."""

    @pytest.mark.parametrize(
        'factory, expected_z_solar',
        [
            (lambda: evolution.COSMIC(), 0.02),
            (lambda: evolution.MergedSiessGenevaPadova(), 0.02),
            (lambda: evolution.Parsec(), 0.015),
            (lambda: evolution.Phillips2020(), 0.015),
            (lambda: evolution.Pisa(), 0.015),
            (lambda: evolution.Baraffe15(), 0.015),
            (lambda: evolution.MergedPhillipsBaraffePisaEkstromParsec(), 0.015),
            (lambda: evolution.MergedBaraffePisaEkstromParsec(), 0.015),
            (lambda: evolution.MergedPisaEkstromParsec(), 0.015),
            (lambda: evolution.MISTv1(version=1.2, synthpop_extension=False), 0.0142),
            (lambda: evolution.Marley2021(), 0.0142),
            (lambda: evolution.MergedFlameSkimmerRedDiamondbackMIST(), 0.0142),
            (lambda: evolution.Ekstrom12(rot=True), 0.014),
            (lambda: evolution.Ekstrom12(rot=False), 0.014),
        ],
    )
    def test_z_solar_identity_across_subclasses(self, factory, expected_z_solar):
        model = factory()
        assert model.z_solar == pytest.approx(expected_z_solar, rel=0.0, abs=0.0)
        z0 = model.Z_from_metallicity(0.0)
        m0 = model.metallicity_from_Z(expected_z_solar)
        assert isinstance(z0, float)
        assert isinstance(m0, float)
        assert z0 == pytest.approx(expected_z_solar, rel=1e-15, abs=0.0)
        assert m0 == pytest.approx(0.0, rel=0.0, abs=1e-15)


class TestConversionMathAndRoundTrips:
    """Verify Z <-> [Z] conversions and cross-model translation accuracy."""

    @pytest.mark.parametrize('metallicity', [-4.0, -1.5, -0.5, 0.0, 0.25, 0.5])
    def test_z_and_metallicity_round_trip(self, metallicity):
        models = [
            evolution.MISTv1(version=1.2, synthpop_extension=False),
            evolution.COSMIC(),
            evolution.Parsec(),
            evolution.Ekstrom12(),
        ]
        for model in models:
            z_val = model.Z_from_metallicity(metallicity)
            assert z_val == pytest.approx(model.z_solar * (10.0 ** metallicity), rel=1e-14)
            metal_rt = model.metallicity_from_Z(z_val)
            assert metal_rt == pytest.approx(metallicity, rel=1e-12, abs=1e-14)

    def test_numpy_scalar_inputs_return_python_float(self):
        mist = evolution.MISTv1(version=1.2, synthpop_extension=False)
        cosmic = evolution.COSMIC()
        z_val = mist.Z_from_metallicity(np.float64(-0.25))
        m_val = mist.metallicity_from_Z(np.float32(0.0142))
        conv = cosmic.convert_metallicity(np.int64(0), mist)
        assert type(z_val) is float
        assert type(m_val) is float
        assert type(conv) is float

    @pytest.mark.parametrize('metallicity', [-2.0, -0.5, 0.0, 0.3])
    def test_all_pairs_cross_model_conversion_preserves_absolute_z(self, metallicity):
        models = [
            evolution.MISTv1(version=1.2, synthpop_extension=False),  # 0.0142
            evolution.COSMIC(),                                       # 0.02
            evolution.Parsec(),                                       # 0.015
            evolution.Ekstrom12(),                                    # 0.014
        ]
        for src in models:
            z_src = src.Z_from_metallicity(metallicity)
            for dst in models:
                m_dst = dst.convert_metallicity(metallicity, src)
                assert isinstance(m_dst, float)
                assert dst.Z_from_metallicity(m_dst) == pytest.approx(z_src, rel=1e-13)
                # Round-trip back to source model
                m_back = src.convert_metallicity(m_dst, dst)
                assert m_back == pytest.approx(metallicity, rel=1e-12, abs=1e-14)

    def test_same_z_solar_conversion_is_exact(self):
        parsec = evolution.Parsec()
        baraffe = evolution.Baraffe15()
        for val in (-1.25, -0.3, 0.0, 0.17):
            assert baraffe.convert_metallicity(val, parsec) == float(val)
            assert parsec.convert_metallicity(val, 0.015) == float(val)

    def test_convert_metallicity_accepts_numeric_and_duck_typed_source(self):
        mist = evolution.MISTv1(version=1.2, synthpop_extension=False)
        cosmic = evolution.COSMIC()
        expected = np.log10(0.0142 / 0.02)

        assert cosmic.convert_metallicity(0.0, mist) == pytest.approx(expected, rel=1e-15)
        assert cosmic.convert_metallicity(0.0, 0.0142) == pytest.approx(expected, rel=1e-15)
        assert cosmic.convert_metallicity(0.0, SimpleNamespace(z_solar=0.0142)) == pytest.approx(
            expected, rel=1e-15
        )


class TestClosestGridZ:
    """Verify nearest-grid snapping and signed delta_Z semantics."""

    def test_mist_solar_rounds_to_0014_grid_point(self):
        mist = evolution.MISTv1(version=1.2, synthpop_extension=False)
        z_near, m_near, delta_z = mist.closest_grid_z(0.0142)
        assert z_near == pytest.approx(0.014, rel=0.0, abs=0.0)
        assert m_near == pytest.approx(np.log10(0.014 / 0.0142), rel=1e-15)
        assert delta_z == pytest.approx(0.014 - 0.0142, rel=1e-15)
        assert delta_z < 0.0

    def test_merged_flameskimmer_mist_hits_00142_exactly(self):
        merged = evolution.MergedFlameSkimmerRedDiamondbackMIST()
        z_near, m_near, delta_z = merged.closest_grid_z(0.0142)
        assert z_near == pytest.approx(0.0142, rel=1e-15)
        assert m_near == pytest.approx(0.0, abs=1e-15)
        assert delta_z == pytest.approx(0.0, abs=1e-15)

    def test_parsec_multi_point_snapping(self):
        parsec = evolution.Parsec()  # z_list = [0.005, 0.015, 0.04], z_solar = 0.015

        z_near, m_near, delta_z = parsec.closest_grid_z(0.014)
        assert z_near == 0.015
        assert m_near == pytest.approx(0.0, abs=1e-15)
        assert delta_z == pytest.approx(0.001, rel=1e-15)

        z_near, m_near, delta_z = parsec.closest_grid_z(0.006)
        assert z_near == 0.005
        assert m_near == pytest.approx(np.log10(0.005 / 0.015), rel=1e-15)
        assert delta_z == pytest.approx(-0.001, rel=1e-15)

        z_near, m_near, delta_z = parsec.closest_grid_z(0.035)
        assert z_near == 0.04
        assert m_near == pytest.approx(np.log10(0.04 / 0.015), rel=1e-15)
        assert delta_z == pytest.approx(0.005, rel=1e-15)

    def test_single_grid_model_rounds_0014_to_002(self):
        # Directly matches the Issue #153 example of Z=0.014 on a Z=0.02-only grid.
        sgp = evolution.MergedSiessGenevaPadova()
        z_near, m_near, delta_z = sgp.closest_grid_z(0.014)
        assert z_near == 0.02
        assert m_near == pytest.approx(0.0, abs=1e-15)
        assert delta_z == pytest.approx(0.006, rel=1e-15)

    def test_cosmic_without_discrete_z_list_raises(self):
        cosmic = evolution.COSMIC()
        with pytest.raises(ValueError, match='z_list'):
            cosmic.closest_grid_z(0.0142)

    @pytest.mark.parametrize('bad_z_list', [[], [0.0, 0.02], [-0.01, 0.02], [np.nan]])
    def test_invalid_z_list_raises(self, bad_z_list):
        model = evolution.StellarEvolution('', [], [], bad_z_list)
        model.z_solar = 0.015
        with pytest.raises(ValueError):
            model.closest_grid_z(0.015)


class TestCompareEvolutionMetallicities:
    """Verify compare_evolution_metallicities table schema, values, and edge cases."""

    EXPECTED_COLUMNS = [
        'model',
        'z_solar',
        'target_Z',
        'equivalent_metallicity',
        'nearest_grid_Z',
        'nearest_grid_metallicity',
        'delta_dex',
    ]

    def test_default_reference_uses_first_model_and_handles_cosmic(self):
        mist = evolution.MISTv1(version=1.2, synthpop_extension=False)
        cosmic = evolution.COSMIC()
        parsec = evolution.Parsec()
        ekstrom = evolution.Ekstrom12()
        merged = evolution.MergedFlameSkimmerRedDiamondbackMIST()

        tab = evolution.compare_evolution_metallicities(
            [mist, cosmic, parsec, ekstrom, merged], metallicity=0.0
        )

        assert isinstance(tab, Table)
        assert tab.colnames == self.EXPECTED_COLUMNS
        assert len(tab) == 5
        assert tab.meta['target_Z'] == pytest.approx(0.0142, rel=1e-15)
        assert tab.meta['z_solar_ref'] == pytest.approx(0.0142, rel=1e-15)
        assert tab.meta['metallicity_ref'] == 0.0

        # Row 0: MISTv1 (z_solar=0.0142, nearest grid Z=0.014)
        assert tab['model'][0] == 'MISTv1.2'
        assert tab['equivalent_metallicity'][0] == 0.0
        assert tab['nearest_grid_Z'][0] == pytest.approx(0.014)
        assert tab['delta_dex'][0] == pytest.approx(np.log10(0.014 / 0.0142), rel=1e-14)

        # Row 1: COSMIC (continuous metallicity -> NaN grid columns)
        assert tab['model'][1] == 'COSMIC'
        assert tab['z_solar'][1] == pytest.approx(0.02)
        assert tab['equivalent_metallicity'][1] == pytest.approx(np.log10(0.0142 / 0.02), rel=1e-14)
        assert np.isnan(tab['nearest_grid_Z'][1])
        assert np.isnan(tab['nearest_grid_metallicity'][1])
        assert np.isnan(tab['delta_dex'][1])

        # Row 2: Parsec (z_solar=0.015, nearest grid Z=0.015)
        assert tab['model'][2] == 'Parsec1.2s'
        assert tab['equivalent_metallicity'][2] == pytest.approx(np.log10(0.0142 / 0.015), rel=1e-14)
        assert tab['nearest_grid_Z'][2] == pytest.approx(0.015)
        assert tab['delta_dex'][2] == pytest.approx(np.log10(0.015 / 0.0142), rel=1e-14)

        # Row 3: Ekstrom12 (z_solar=0.014, nearest grid Z=0.014)
        assert tab['model'][3] == 'Ekstrom12-rot'
        assert tab['equivalent_metallicity'][3] == pytest.approx(np.log10(0.0142 / 0.014), rel=1e-14)
        assert tab['nearest_grid_Z'][3] == pytest.approx(0.014)
        assert tab['delta_dex'][3] == pytest.approx(np.log10(0.014 / 0.0142), rel=1e-14)

        # Row 4: MergedFlameSkimmerRedDiamondbackMIST hits Z=0.0142 exactly
        assert tab['delta_dex'][4] == 0.0

    def test_explicit_z_solar_ref_float_and_model(self):
        mist = evolution.MISTv1(version=1.2, synthpop_extension=False)
        cosmic = evolution.COSMIC()

        tab_float = evolution.compare_evolution_metallicities(
            [mist, cosmic], metallicity=-0.5, z_solar_ref=0.02
        )
        tab_model = evolution.compare_evolution_metallicities(
            [mist, cosmic], metallicity=-0.5, z_solar_ref=cosmic
        )

        expected_z = 0.02 * (10.0 ** -0.5)
        assert tab_float['target_Z'][0] == pytest.approx(expected_z, rel=1e-14)
        assert tab_float['equivalent_metallicity'][1] == -0.5
        np.testing.assert_allclose(
            tab_float['equivalent_metallicity'], tab_model['equivalent_metallicity'], rtol=1e-15
        )

    def test_absolute_z_mode(self):
        models = [
            evolution.MISTv1(version=1.2, synthpop_extension=False),
            evolution.Parsec(),
            evolution.Ekstrom12(),
            evolution.COSMIC(),
        ]
        tab = evolution.compare_evolution_metallicities(models, absolute_z=0.014)

        assert tab.meta['target_Z'] == pytest.approx(0.014)
        assert 'z_solar_ref' not in tab.meta
        np.testing.assert_allclose(tab['target_Z'], 0.014)
        # MISTv1 and Ekstrom12 both contain Z=0.014 directly on their grids.
        assert tab['delta_dex'][0] == 0.0
        assert tab['delta_dex'][2] == 0.0
        assert tab['equivalent_metallicity'][2] == pytest.approx(0.0, abs=1e-15)

    def test_display_names_fallback_for_all_real_subclasses(self):
        models = _instantiate_all_real_models()
        tab = evolution.compare_evolution_metallicities((m for m in models), absolute_z=0.015)
        assert len(tab) == len(models)
        names = list(tab['model'])
        assert 'None' not in names
        assert 'Phillips2020' in names
        assert 'Marley2021' in names
        assert 'MergedPhillipsBaraffePisaEkstromParsec' in names

    def test_empty_z_list_subclass_treated_as_no_discrete_grid(self):
        custom = evolution.StellarEvolution('', [], [], [])
        custom.z_solar = 0.018
        custom.model_version_name = 'CustomContinuous'
        tab = evolution.compare_evolution_metallicities([custom], absolute_z=0.018)
        assert tab['model'][0] == 'CustomContinuous'
        assert tab['equivalent_metallicity'][0] == pytest.approx(0.0, abs=1e-15)
        assert np.isnan(tab['nearest_grid_Z'][0])
        assert np.isnan(tab['nearest_grid_metallicity'][0])
        assert np.isnan(tab['delta_dex'][0])


class TestInputValidation:
    """Verify clear exceptions on invalid inputs and misconfigured models."""

    def test_missing_or_invalid_z_solar_on_model(self):
        bare = evolution.StellarEvolution('', [], [], [0.015])
        with pytest.raises(AttributeError, match='z_solar'):
            bare.Z_from_metallicity(0.0)
        with pytest.raises(AttributeError, match='z_solar'):
            bare.metallicity_from_Z(0.015)
        with pytest.raises(AttributeError, match='z_solar'):
            bare.convert_metallicity(0.0, 0.02)
        with pytest.raises(AttributeError, match='z_solar'):
            bare.closest_grid_z(0.015)

        parsec = evolution.Parsec()
        with pytest.raises(AttributeError, match='z_solar'):
            parsec.convert_metallicity(0.0, bare)

        bad_zero = evolution.StellarEvolution('', [], [], [0.015])
        bad_zero.z_solar = 0.0
        with pytest.raises(ValueError, match='positive'):
            bad_zero.Z_from_metallicity(0.0)

        bad_bool = evolution.StellarEvolution('', [], [], [0.015])
        bad_bool.z_solar = True
        with pytest.raises(TypeError):
            bad_bool.Z_from_metallicity(0.0)

    @pytest.mark.parametrize('bad_z', [0.0, -0.014, np.nan, np.inf, -np.inf])
    def test_non_positive_or_non_finite_z_raises_value_error(self, bad_z):
        parsec = evolution.Parsec()
        with pytest.raises(ValueError):
            parsec.metallicity_from_Z(bad_z)
        with pytest.raises(ValueError):
            parsec.closest_grid_z(bad_z)
        with pytest.raises(ValueError):
            parsec.convert_metallicity(0.0, bad_z)
        with pytest.raises(ValueError):
            evolution.compare_evolution_metallicities([parsec], absolute_z=bad_z)

    @pytest.mark.parametrize('bad_val', [True, False, np.bool_(True), '0.0', None, [0.0]])
    def test_wrong_types_raise_type_error(self, bad_val):
        parsec = evolution.Parsec()
        with pytest.raises(TypeError):
            parsec.Z_from_metallicity(bad_val)
        with pytest.raises(TypeError):
            parsec.metallicity_from_Z(bad_val)
        with pytest.raises(TypeError):
            parsec.closest_grid_z(bad_val)
        with pytest.raises(TypeError):
            parsec.convert_metallicity(0.0, bad_val)

    @pytest.mark.parametrize('bad_metal', [np.nan, np.inf, -np.inf, 1000.0, -1000.0])
    def test_invalid_or_overflow_metallicity_raises_value_error(self, bad_metal):
        parsec = evolution.Parsec()
        with pytest.raises(ValueError):
            parsec.Z_from_metallicity(bad_metal)

    def test_compare_evolution_metallicities_invalid_args(self):
        parsec = evolution.Parsec()
        cosmic = evolution.COSMIC()

        with pytest.raises(ValueError):
            evolution.compare_evolution_metallicities([])
        with pytest.raises(TypeError):
            evolution.compare_evolution_metallicities(parsec)
        with pytest.raises(TypeError):
            evolution.compare_evolution_metallicities('Parsec')
        with pytest.raises(TypeError):
            evolution.compare_evolution_metallicities([parsec, 'not_a_model'])
        with pytest.raises(ValueError):
            evolution.compare_evolution_metallicities([parsec, cosmic], absolute_z=0.015, z_solar_ref=0.02)
        with pytest.raises(ValueError):
            evolution.compare_evolution_metallicities([parsec, cosmic], metallicity=-0.5, absolute_z=0.015)


class TestIsochroneMetadata:
    """Verify additive iso.meta['z_solar'] and iso.meta['z_act'] keys."""

    def test_lightweight_subclass_stub_metadata_and_conversions(self):
        class _StubEvolution(evolution.StellarEvolution):
            def __init__(self):
                super().__init__('', [7.0], [1.0], [0.005, 0.014, 0.025])
                self.z_solar = 0.0142
                self.model_version_name = 'StubEvo'

            def isochrone(self, age=1.0e7, metallicity=0.0):
                z_defined = self.Z_from_metallicity(metallicity)
                z_act, metal_act, _ = self.closest_grid_z(z_defined)
                iso = Table({'mass': [0.5, 1.0], 'logT': [3.6, 3.76], 'logL': [-1.0, 0.0]})
                iso.meta['log_age'] = np.log10(age)
                iso.meta['metallicity_in'] = metallicity
                iso.meta['metallicity_act'] = metal_act
                iso.meta['z_solar'] = float(self.z_solar)
                iso.meta['z_act'] = z_act
                return iso

        stub = _StubEvolution()
        iso = stub.isochrone(age=1.0e7, metallicity=0.0)
        assert iso.meta['z_solar'] == 0.0142
        assert iso.meta['z_act'] == 0.014
        assert iso.meta['metallicity_act'] == pytest.approx(np.log10(0.014 / 0.0142), rel=1e-15)
        assert stub.Z_from_metallicity(iso.meta['metallicity_act']) == pytest.approx(
            iso.meta['z_act'], rel=1e-15
        )

    def test_all_table_returning_subclasses_populate_z_solar_and_z_act(
        self, tmp_path, monkeypatch
    ):
        """Exercise every real Table-returning isochrone() method with tiny synthetic files."""
        evo_root = tmp_path / 'evolution'
        evo_root.mkdir()
        (evo_root / 'grid_version.txt').write_text('grid_version\n3.1\n')
        monkeypatch.setattr(evolution, 'models_dir', str(evo_root) + '/')

        def _write_fits(rel_path, data):
            path = evo_root / rel_path
            path.parent.mkdir(parents=True, exist_ok=True)
            Table(data).write(path, format='fits', overwrite=True)

        def _write_ascii(rel_path, rows):
            path = evo_root / rel_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('\n'.join(' '.join(str(x) for x in r) for r in rows) + '\n')

        # 1. Ekstrom12
        _write_fits(
            'Ekstrom2012/iso/z014/rot/iso_7.00.fits',
            {
                'col1': [7.0, 7.0],
                'col3': [1.0, 2.0],
                'col4': [0.014, 0.014],
                'col6': [1.0, 1.98],
                'col7': [0.0, 1.2],
                'col8': [3.76, 3.95],
                'col9': [3.76, 3.95],
                'col22': [4.4, 4.2],
            },
        )
        # 2. Parsec (also test off-grid metallicity=-0.1 snapping to z=0.015)
        _write_fits(
            'ParsecV1.2s/iso/z015/iso_7.00.fits',
            {
                'col1': [0.015, 0.015],
                'col2': [7.0, 7.0],
                'col3': [1.0, 2.0],
                'col4': [1.0, 2.0],
                'col5': [0.0, 1.1],
                'col6': [3.76, 3.9],
                'col7': [4.4, 4.2],
                'col15': [1, 1],
            },
        )
        # 3. Phillips2020
        _write_fits(
            f'Phillips2020/iso/z00/iso_{6.0:.15f}.fits',
            {
                'Z': [0.015, 0.015],
                'Age': [6.0, 6.0],
                'Mass': [0.02, 0.05],
                'Mass_current': [0.02, 0.05],
                'Luminosity': [-3.5, -2.5],
                'Teff': [3.2, 3.4],
                'Gravity': [4.0, 4.2],
            },
        )
        # 4. Marley2021
        _write_fits(
            'Marley2021/iso/zp00/iso_7.0.fits',
            {
                'Z': [0.0142, 0.0142],
                'Age': [7.0, 7.0],
                'Mass': [0.02, 0.05],
                'Mass_current': [0.02, 0.05],
                'log_L': [-3.5, -2.5],
                'Teff': [3.2, 3.4],
                'logg': [4.0, 4.2],
                'Radius': [0.1, 0.12],
            },
        )
        # 5. Pisa
        _write_fits(
            'Pisa2011/iso/z015/iso_7.00.fits',
            {
                'col1': [0.0, 1.0],
                'col2': [3.76, 3.9],
                'col3': [1.0, 2.0],
                'col4': [4.4, 4.2],
            },
        )
        # 6. Baraffe15
        _write_fits(
            'Baraffe15/iso/z015/iso_7.00.fits',
            {
                'Mass': [0.5, 1.0],
                'Teff': [3800.0, 5700.0],
                'logL': [-1.0, 0.0],
                'logG': [4.5, 4.4],
            },
        )
        # 7. MISTv1 (version=1.2, synthpop_extension=False)
        _write_fits(
            'MISTv1/v1.2/iso/z014/iso_7.00.fits',
            {
                'col2': [7.0, 7.0],
                'col3': [1.0, 2.0],
                'col4': [1.0, 2.0],
                'col9': [0.0, 1.2],
                'col14': [3.76, 3.95],
                'col17': [4.4, 4.2],
                'col79': [0, 0],
            },
        )
        # 8. MergedFlameSkimmerRedDiamondbackMIST
        _write_fits(
            'merged/flame_red_diamondback_mist/iso/z014/iso_7.00.fits',
            {
                'mass': [0.5, 1.0],
                'mass_current': [0.5, 1.0],
                'logT': [3.6, 3.76],
                'logL': [-1.0, 0.0],
                'logg': [4.5, 4.4],
                'phase': [0, 0],
            },
        )
        # 9. MergedPhillipsBaraffePisaEkstromParsec (ascii)
        _write_ascii(
            'merged/phillips_baraffe_pisa_ekstrom_parsec/z015_rot/iso_7.00.dat',
            [
                [0.5, 3.6, -1.0, 4.5, 3.6, 0.5, 0, 1],
                [1.0, 3.76, 0.0, 4.4, 3.76, 1.0, 0, 1],
            ],
        )
        # 10. MergedBaraffePisaEkstromParsec (fits)
        _write_fits(
            'merged/baraffe_pisa_ekstrom_parsec/z015_rot/iso_7.00.fits',
            {
                'col1': [0.5, 1.0],
                'col2': [3.6, 3.76],
                'col3': [-1.0, 0.0],
                'col4': [4.5, 4.4],
                'col5': [3.6, 3.76],
                'col6': [0.5, 1.0],
                'col7': [0, 0],
                'col8': [1, 1],
            },
        )
        # 11. MergedPisaEkstromParsec (fits)
        _write_fits(
            'merged/pisa_ekstrom_parsec/z015_rot/iso_7.00.fits',
            {
                'col1': [0.5, 1.0],
                'col2': [3.6, 3.76],
                'col3': [-1.0, 0.0],
                'col4': [4.5, 4.4],
                'col5': [3.6, 3.76],
                'col6': [1, 1],
            },
        )
        # 12. MergedSiessGenevaPadova (ascii, .fits filename per upstream reader)
        _write_ascii(
            'merged/siess_meynetMaeder_padova/z02/iso_7.00.fits',
            [
                [0.5, 3.6, -1.0, 4.5, 3.6, 1],
                [1.0, 3.76, 0.0, 4.4, 3.76, 1],
            ],
        )

        cases = [
            (evolution.Ekstrom12(rot=True), 1.0e7, 0.0, 0.014, 0.014),
            (evolution.Parsec(), 1.0e7, -0.1, 0.015, 0.015),
            (evolution.Phillips2020(), 1.0e6, 0.0, 0.015, 0.015),
            (evolution.Marley2021(), 1.0e7, 0.0, 0.0142, 0.0142),
            (evolution.Pisa(), 1.0e7, 0.0, 0.015, 0.015),
            (evolution.Baraffe15(), 1.0e7, 0.0, 0.015, 0.015),
            (evolution.MISTv1(version=1.2, synthpop_extension=False), 1.0e7, 0.0, 0.0142, 0.014),
            (evolution.MergedFlameSkimmerRedDiamondbackMIST(), 1.0e7, 0.0, 0.0142, 0.0142),
            (evolution.MergedPhillipsBaraffePisaEkstromParsec(rot=True), 1.0e7, 0.0, 0.015, 0.015),
            (evolution.MergedBaraffePisaEkstromParsec(rot=True), 1.0e7, 0.0, 0.015, 0.015),
            (evolution.MergedPisaEkstromParsec(rot=True), 1.0e7, 0.0, 0.015, 0.015),
            (evolution.MergedSiessGenevaPadova(), 1.0e7, 0.0, 0.02, 0.02),
        ]

        for model, age, metal_in, exp_z_solar, exp_z_act in cases:
            iso = model.isochrone(age=age, metallicity=metal_in)
            assert 'log_age' in iso.meta
            assert iso.meta['metallicity_in'] == pytest.approx(metal_in)
            assert 'metallicity_act' in iso.meta
            assert type(iso.meta['z_solar']) is float
            assert type(iso.meta['z_act']) is float
            assert iso.meta['z_solar'] == pytest.approx(exp_z_solar, rel=1e-15)
            assert iso.meta['z_act'] == pytest.approx(exp_z_act, rel=1e-15)
            # Check consistency between metallicity_act and z_act on grid-reporting models
            if not isinstance(model, (evolution.Phillips2020, evolution.Marley2021)):
                assert model.Z_from_metallicity(iso.meta['metallicity_act']) == pytest.approx(
                    iso.meta['z_act'], rel=1e-14
                )
