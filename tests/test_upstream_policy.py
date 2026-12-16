import contextlib,io,unittest
from swifthead.benchmarks.run import parser
from swifthead.benchmarks.evaluate import main
from unittest.mock import patch

class UpstreamPolicy(unittest.TestCase):
    def test_default_and_no_simt(self):
        args=['--model','a/b','--out','x']
        self.assertEqual(parser().parse_args(args).flash_backends,['official'])
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            parser().parse_args(args+['--flash-backends','simt'])
    def test_no_legacy_e2e(self):
        with patch('sys.argv',['evaluate','--model','a/b','--out','x','--methods','flashhead']),contextlib.redirect_stderr(io.StringIO()) as stderr,self.assertRaises(SystemExit):
            main()
        self.assertIn('Legacy SIMT E2E is retired',stderr.getvalue())
