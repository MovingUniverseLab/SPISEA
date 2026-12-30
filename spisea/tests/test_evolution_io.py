import numpy as np
import pytest
from astropy.table import Table

from spisea import evolution


@pytest.mark.parametrize('rot, flag', [(True, 'r'), (False, 'n')])
def test_ekstrom_rotation(tmp_path, monkeypatch, rot, flag):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'tracks.txt').write_text('M_ini mass\n0.8 0.8\n1.0 0.9\n')
    evolution.Ekstrom12.create_iso(['tracks.txt'], [[6.0]], rot=rot)
    assert list(Table.read('tmp0.fits')['Rot']) == [flag, flag]


def test_pisa_gravity(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evolution, 'models_dir', '.')
    directory = tmp_path / 'Pisa2011/iso/iso_orig/z015'
    directory.mkdir(parents=True)
    model = directory / 'iso_6.0.dat'
    original = '0.0 3.76 1.0\n0.1 3.8 1.1\n'
    model.write_text(original)
    data = evolution.get_orig_pisa_isochrones()
    assert np.all(np.isfinite(data.isochrones[0].log_g))
    assert model.read_text() == original
