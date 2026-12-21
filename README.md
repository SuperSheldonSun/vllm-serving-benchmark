# Concurrency and Prefix Caching in vLLM

**Yibo Sun** · Qwen2.5-7B-Instruct · NVIDIA A100 SXM4 80 GB · BF16

I built an asynchronous streaming client to measure how concurrency and prompt reuse affect LLM inference on one GPU. I ran 42 experiments with 11,136 requests, recording time to first token (TTFT), time per output token (TPOT), end-to-end latency and the number of input tokens vLLM served from its cache.

**Concurrency 8 delivered 602 output tokens/s** while keeping p99 TTFT below one second and p99 TPOT below 50 ms in all three runs. At concurrency 128, throughput reached 2,154 tokens/s, but p99 TTFT reached 8.88 seconds. In a separate experiment at concurrency 16, caching a shared 2,048-token prefix increased throughput by **2.19×** and reduced p99 TTFT by **90%**.

[Run measurements](data/summary.csv) · [Individual requests](data/requests.csv) · [Environment and experiment plan](data/config.json)

## How much concurrency can one A100 sustain?

I sent independent prompts of 1,024 tokens and generated 256 tokens per request. Each worker submitted its next request as soon as the previous stream ended. Automatic prefix caching (APC) was enabled throughout the sweep, but the independent prompts produced no cache hits.

![Median throughput and worst-run p99 time to first token for eight concurrency limits. The highlighted points mark concurrency 8.](data/concurrency.png)

The open circles mark the fastest tested setting that met both latency limits. The dashed line marks the one-second TTFT limit. For each cap, I report the median throughput and the highest per-run p99 for each latency metric across three repeats. [Concurrency results](data/sweep.csv)

| Concurrent requests | Output tokens/s | Gain from doubling | p99 TTFT (ms) | p99 TPOT (ms) |
|---:|---:|---:|---:|---:|
| 1 | 91.9 | — | 78 | 10.7 |
| 2 | 178.3 | 94.0% | 142 | 11.0 |
| 4 | 338.9 | 90.0% | 277 | 11.5 |
| **8** | **601.7** | **77.5%** | **534** | **13.1** |
| 16 | 1,008.1 | 67.5% | 1,035 | 15.6 |
| 32 | 1,513.9 | 50.2% | 2,058 | 20.9 |
| 64 | 1,915.4 | 26.5% | 4,089 | 33.0 |
| 128 | 2,154.4 | 12.5% | 8,878 | 59.2 |

**The first token became the constraint at concurrency 16.** Its p99 arrived in 1.018–1.035 seconds across the three runs, just above the one-second target. Once generation started, p99 TPOT stayed below 16 ms. The first tested cap to exceed the 50 ms TPOT limit was 128.

**Throughput gains narrowed at high concurrency.** Moving from 64 to 128 added 239 output tokens/s, a 12.5% gain. The worst p99 first-token wait grew by 4.79 seconds. For a batch job that can tolerate the wait, 64 already delivered 89% of the highest measured throughput.

### Why did a small number of requests wait so long?

I split each run at the first *C* requests, where *C* is the concurrency cap. The server had already warmed up. At the start of the timed run, all workers submitted requests together. Subsequent requests arrived as earlier streams finished.

| Cap | First wave over 1 s | Later requests over 1 s | Longest later TTFT |
|---:|---:|---:|---:|
| 16 | 6 / 48 | 0 / 336 | 390 ms |
| 32 | 55 / 96 | 0 / 672 | 403 ms |
| 64 | 154 / 192 | 0 / 1,344 | 442 ms |
| 128 | 350 / 384 | 0 / 2,688 | 809 ms |

All **565 requests** that waited more than a second belonged to the first wave. At concurrency 16, just two requests per run crossed that threshold. With 128 requests per run, those two observations were enough to push p99 above one second.

I kept the first wave in every reported percentile. The result matters for a service that receives bursts. For a service with a steady arrival rate, I would test paced arrivals before adopting the same cap. Client timestamps alone cannot separate scheduler queueing, prompt processing and client overhead.

## When does prefix caching help?

I held the input length at 2,176 tokens, the output length at 128 and concurrency at 16. Within each pair, I sent the same token IDs with APC off and on. A separate untimed request primed the shared prefix with a different suffix. Each setting used 256 measured requests per run and three repeats.

![With caching off, throughput remains near 549 tokens per second. With caching on, it rises to 1,204 as the shared prefix grows.](data/prefix.png)

The bars show the median of three runs. For the comparisons below, I calculated each change within a matched pair and then took the median of the three changes. Positive reductions mean shorter waits. [All nine paired comparisons](data/pairs.csv)

| Shared input tokens | Input served from cache | Throughput on / off | p50 TTFT reduction | p99 TTFT reduction |
|---:|---:|---:|---:|---:|
| 0 | 0.0% | 0.998× | −0.2% | −1.5% |
| 1,024 | 47.1% | 1.356× | 56.6% | 42.6% |
| **2,048** | **94.1%** | **2.192×** | **64.0%** | **90.0%** |

**The zero-prefix control showed little change.** Without any shared tokens, the throughput ratio ranged from 0.994× to 1.001×. With APC disabled, throughput stayed between 548 and 550 tokens/s across all three prefix lengths. Repeating the same token sequence alone did little for throughput.

**Partial reuse helped, but the tail still missed the target.** Sharing 1,024 tokens brought median throughput to 745 tokens/s. The median of the three p99 TTFT values was still 1.09 seconds. With 2,048 shared tokens, vLLM reported 2,048 cached tokens for every measured request, leaving only 128 new prompt tokens to process.

**The benefit extended to the full response.** At the longest prefix, median first-token latency fell from 402 to 145 ms and median time to the last token fell from **3.73 to 1.70 seconds**. The throughput ratio stayed between 2.188× and 2.196× across repeats. The 94.1% cache figure applies to input tokens only. The model still generated all 128 output tokens.

## Conclusions for serving

For the independent-prompt workload, I would start at **eight concurrent requests** under the stated latency limits and test caps 9–15 next. For repeated questions about a shared document, I would first put the stable content at the beginning of the prompt and measure actual reuse. At concurrency 16 in the prefix experiment, only the 2,048-token prefix met the one-second p99 TTFT limit in every run.

These decisions apply to the measured workloads. The two experiments use different sequence lengths, so I compare APC only within matched pairs. The client and server ran on the same host with synthetic token IDs, greedy decoding and fixed output lengths. The cache was warm, and all APC-on runs preceded APC-off runs. Three repeats give limited evidence about time drift and rare events, especially at low concurrency.

## Measurement and reproduction

The [client](bench.py) timestamps the first and last token-bearing events in each HTTP stream. TPOT is the elapsed time between them divided by the output length minus one. Its p99 is across per-request averages. Throughput divides generated tokens by wall time, including the initial burst and the final requests to finish.

The sweep used 6,528 requests across eight caps, with `max(64, 8 × cap)` requests per run. The paired experiment used 4,608 requests. In [requests.csv](data/requests.csv), `run` is the zero-based row position in [summary.csv](data/summary.csv), excluding the header. The one-based `index` records submission order within each run. The [report code](report.py) checks completion before ranking configurations.

### Rebuild the figures without a GPU

Run from the repository root with Python 3.11. The [plot script](plot.py) reads the published sweep and run-level CSVs. The [tests](test_bench.py) recompute all run-level summaries from individual requests and recorded run durations.

```bash
python -m pip install matplotlib==3.10.8 numpy==2.2.6 aiohttp==3.13.2
python plot.py
python -m unittest -v
```

### Repeat the benchmark on a GPU

I used vLLM 0.11.2, PyTorch 2.9.0 and CUDA 12.8 on a single A100 SXM4 80 GB. The [runner](run.sh) expects x86-64 Linux, a compatible NVIDIA driver, Python 3, pip and a writable `/workspace`. It creates a virtual environment, installs the locked dependencies and downloads the pinned Qwen model. The full run writes to `results/full/`.

```bash
bash run.sh smoke
bash run.sh full
```

To check sensitivity to run order, use `bash run.sh full --off-first --out results/reverse`. To evaluate different latency limits on a completed local run, use `bash run.sh report --out results/full --ttft 500 --tpot 40`.
