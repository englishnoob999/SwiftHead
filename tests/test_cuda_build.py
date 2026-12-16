import os
import unittest
from unittest.mock import patch
from swifthead.kernels import build, mma, warp


class TestCudaBuild(unittest.TestCase):
    def setUp(self):
        build._load.cache_clear()

    def tearDown(self):
        build._load.cache_clear()

    def test_explicit_arch_ignores_image_arch_list(self):
        from torch.utils.cpp_extension import _get_cuda_arch_flags
        with patch.dict(os.environ, {'TORCH_CUDA_ARCH_LIST': '7.5;8.0;8.9'}), \
             patch('torch.cuda.get_device_capability', return_value=(8, 9)), \
             patch('torch.utils.cpp_extension.load') as load:
            mma.extension()
            args = load.call_args.kwargs
            flags = args['extra_cuda_cflags']
            self.assertEqual(args['name'], 'swifthead_mma_v2_sm89')
            self.assertEqual([f for f in flags if 'gencode' in f],
                             ['-gencode=arch=compute_89,code=sm_89'])
            self.assertEqual(_get_cuda_arch_flags(flags), [])
            self.assertEqual(os.environ['TORCH_CUDA_ARCH_LIST'], '7.5;8.0;8.9')
            mma.extension()
            self.assertEqual(load.call_count, 1)
            warp.extension()
            self.assertEqual(load.call_args.kwargs['name'], 'swifthead_warp_v4_sm89')

    def test_three_bit_uses_separate_extensions(self):
        with patch('torch.cuda.get_device_capability', return_value=(8, 9)), \
             patch('torch.utils.cpp_extension.load') as load:
            for mod, name in ((warp,'warp3'),(mma,'mma3')):
                mod.extension(3)
                args=load.call_args.kwargs
                self.assertEqual(args['name'],f'swifthead_{name}_v1_sm89')
                self.assertTrue(args['sources'][0].endswith(f'/{name}.cu'))

    def test_mma_rejects_turing_before_build(self):
        with patch('torch.cuda.get_device_capability', return_value=(7, 5)), \
             patch('torch.utils.cpp_extension.load') as load:
            with self.assertRaisesRegex(RuntimeError, 'SM 8.0'):
                mma.extension()
            load.assert_not_called()
            warp.extension()
            self.assertIn('sm_75', ' '.join(load.call_args.kwargs['extra_cuda_cflags']))

    def test_different_architecture_uses_distinct_cache(self):
        with patch('torch.cuda.get_device_capability', side_effect=[(8, 9), (12, 0)]), \
             patch('torch.utils.cpp_extension.load') as load:
            mma.extension()
            mma.extension()
            self.assertEqual([c.kwargs['name'] for c in load.call_args_list],
                             ['swifthead_mma_v2_sm89', 'swifthead_mma_v2_sm120'])


if __name__ == '__main__':
    unittest.main()
