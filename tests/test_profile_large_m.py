import unittest
from swifthead.benchmarks.profile_large_m import logical_bytes,configs

class ProfileLargeMTests(unittest.TestCase):
    def test_bytes(self):
        a=logical_bytes(128,151936,4096,512,2,1)
        b=logical_bytes(128,151936,4096,512,2,4)
        self.assertEqual(a['coarse_mma_tile_weight_bytes'],4*b['coarse_mma_tile_weight_bytes'])
        self.assertEqual(a['refine_weight_bytes'],128*512*4096*2)
        self.assertIsNone(logical_bytes(1,32,32,8,1,1)['coarse_mma_tile_weight_bytes'])
    def test_configs(self):
        self.assertEqual(len(list(configs(1,True))),1)
        for c in list(configs(128,True))[1:]:
            self.assertIn(c['rp'],(1,2,4,8));self.assertLessEqual(c['rp']*c['tile']//(c['warps']*8),16)
