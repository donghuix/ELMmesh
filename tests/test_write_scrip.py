"""Tests for healpix_utils.write_scrip()'s nside attribute."""
import os
import tempfile
import unittest

import netCDF4 as nc
import numpy as np

from healpix_utils import write_scrip


class TestWriteScripNside(unittest.TestCase):

    def test_nside_attribute_round_trips(self):
        nside = 8
        mask = np.zeros(12 * nside**2, dtype=bool)
        mask[:5] = True

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.nc")
            write_scrip(nside, mask, path, compress=False)

            with nc.Dataset(path) as ds:
                self.assertTrue(hasattr(ds, "nside"),
                                 "write_scrip() did not write a 'nside' "
                                 "global attribute")
                self.assertEqual(int(ds.nside), nside)


if __name__ == "__main__":
    unittest.main()
