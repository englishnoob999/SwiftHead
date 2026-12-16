import tempfile,unittest,json
from pathlib import Path
from types import SimpleNamespace
from swifthead.benchmarks.official_match import config_assets,parser,MODEL
from swifthead.benchmarks.official_worker import request_metrics
class OfficialMatch(unittest.TestCase):
    def test_default(self):
        a=parser().parse_args(['--out','x']);self.assertEqual(a.model,MODEL);self.assertEqual(a.methods,['stock','swifthead','flashhead']);self.assertEqual(a.candidates,2048)
    def test_assets(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'config.json').write_text(json.dumps(dict(flash_head_cache_dir='flash_head_assets',architectures=['FlashHeadQwen3ForCausalLM'])))
            with self.assertRaises(FileNotFoundError):config_assets(p)
            (p/'flash_head_assets').mkdir();f=p/'flash_head_assets'/'clustering_cache.safetensors';f.touch();self.assertEqual(config_assets(p)[1],f)
    def test_metrics(self):
        out=SimpleNamespace(metrics=SimpleNamespace(first_token_time=1.2,arrival_time=1.,last_token_time=1.3),outputs=[SimpleNamespace(token_ids=[1,2,3])]);a,b=request_metrics(out);self.assertAlmostEqual(a,200);self.assertAlmostEqual(b,50)
        self.assertEqual(request_metrics(SimpleNamespace(metrics=None)),(None,None))
