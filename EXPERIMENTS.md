# Docker Compose experiments

既存ベンチマークと同じコンテナからvLLMのHTTPサーバーを起動する場合は [vLLMプラグインの起動手順](docs/vllm-plugin.md) を参照。

この手順は同梱の `compose.yaml` を使い、LinuxのNVIDIA GPUホストで既存のベンチマークを実行する。参照環境はL40S、vLLM 0.34.0 V2、FP16 LM Head。CUDA拡張のJITビルドには、コンテナ内で `nvcc` が使えるCUDA開発環境が必要。Humming Dense/Compactを測る場合は、互換Hummingを含む既存の実験イメージを `VLLM_IMAGE` で指定する。最初のsmokeはPacked経路を指定する。

## 起動

Docker ComposeとNVIDIA Container Toolkitをセットアップ済みのホストで、展開先の `swifthead/` に移動する。ホスト上の既存Hugging Faceキャッシュに以下の2モデルの完全なsnapshotを用意する。既定は `$HOME/.cache/huggingface`。別の場所を使う場合は `HF_CACHE_DIR` に絶対パスを指定する。

- Target `JunHowie/Qwen3-8B-GPTQ-Int4` · revision `f08c8ea5f60e1fe34ff4a45edb58e8ca958560c3`
- Draft `RedHatAI/Qwen3-8B-speculator.eagle3` · revision `08610ffa01dd9f16731fe8f627b85905b6aa51c4`

`compose.yaml` のGPU予約は元の `device_ids: ["0,1"]` を使用する。以下では先に2枚が見える構成を確認して、smokeだけ1枚で実行する。ホストにGPUが1枚の場合やNVIDIA runtimeが予約を受け付けない場合は、ローカルの `compose.yaml` の `device_ids` を1枚なら `["0"]`、2枚なら `["0", "1"]` に設定し、`--force-recreate` で再起動する。

```bash
export HF_CACHE_DIR="$HOME/.cache/huggingface"
mkdir -p cache/runtime/{triton,torch_extensions,pip}
docker compose up -d swifthead
docker compose logs --tail 50 swifthead
docker compose exec swifthead nvidia-smi -L
docker compose exec swifthead nvcc --version
docker compose exec swifthead bash
```

## 最初のGPU確認

コンテナ内で実行する。revisionを固定したパスを指定し、`B=1` のstockとSwiftHead bothを短時間で比較する。起動時にCUDA拡張のコンパイルが発生する。`OUT` には実行ごとに新しいパスを使う。

```bash
export MODEL="$HF_HUB_CACHE/models--JunHowie--Qwen3-8B-GPTQ-Int4/snapshots/f08c8ea5f60e1fe34ff4a45edb58e8ca958560c3"
export DRAFT_MODEL="$HF_HUB_CACHE/models--RedHatAI--Qwen3-8B-speculator.eagle3/snapshots/08610ffa01dd9f16731fe8f627b85905b6aa51c4"
test -f "$MODEL/config.json" && test -f "$DRAFT_MODEL/config.json"

CUDA_VISIBLE_DEVICES=0 TP=1 DRAFT_TP=1 SPEC_METHOD=eagle3 \
  QUICK=1 PERSISTENT=1 BATCHES=1 MAX_TOKENS=64 \
  TARGET_BITS=2 DRAFT_BITS=2 TARGET_CANDIDATES=128 DRAFT_CANDIDATES=128 \
  TARGET_COARSE_BACKEND=packed DRAFT_COARSE_BACKEND=packed COMPACT_GREEDY=on \
  OUT="results/compose_smoke_tp1_$(date -u +%Y%m%dT%H%M%SZ)" \
  bash scripts/bench_speculative.sh
```

成功時は `spec/manifest.json` の `complete` が `true` になり、stockと `swifthead-both_2` の `summary.json` が生成される。SwiftHeadの `routes.json` でtarget/draftの加速経路を確認する。GPU検証の共有には、最後の集計表、完了manifest、両summary、SwiftHeadのroutesがあれば着手できる。失敗時は `docker compose logs --tail 100 swifthead` と該当workerのエラーを確認する。

2枚でのgreedy EAGLE3本測定とHumming Compactのmicrobenchmarkは [ベンチマーク手順](docs/benchmarking.md) を参照。`QUICK=1` は固定出力長の速度測定。精度評価は `QUICK=0 PERSISTENT=0` で行う。[評価コマンド](RESEARCH.md)

## 実行記録

2026-12-15に共有されたB=1のspecスモークテスト集計。

| Method | Output tok/s | vs stock spec | Accept | AcceptLen | TargetCov | DraftCov | TargetGraph | DraftGraph | GraphPad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stock | 249.58 | +0.00% | 56.94% | 2.708 | — | — | — | — | — |
| swifthead-both_2 | 309.73 | +24.10% | 56.94% | 2.708 | 100.00% | 100.00% | 100.00% | 98.63% | 0.00% |

stockとSwiftHeadの両方が集計され、SwiftHeadのtarget/draft加速経路の利用が記録された。集計表を出典とし、実行設定・選択されたbackend・完了manifestの照合は元のJSONを取得した時点で行う。スモークテストでは精度と出力列一致率の値は空欄。Technical Reportの本測定は別のアーカイブ済みrunを使用する。
