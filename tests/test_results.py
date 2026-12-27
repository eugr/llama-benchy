import csv
import json

import pytest

from llama_benchy.client import RequestResult
from llama_benchy.results import BenchmarkResults


def test_decode_throughput_uses_observed_token_interval():
    result = RequestResult(
        start_ts=0.0,
        first_response_ts=1.0,
        first_token_ts=1.0,
        end_ts=1.35,
        prompt_tokens=100,
        total_tokens=4,
        token_timestamps=[1.0, 1.1, 1.2, 1.3],
    )

    results = BenchmarkResults()
    results.add("model", 100, 4, 0, 1, [[result]], latency=0.0, expected_pp_tokens=100)

    assert results.runs[0].tg_throughput is not None
    assert results.runs[0].tg_throughput.mean == pytest.approx(10.0)


def test_burst_output_does_not_report_decode_throughput():
    result = RequestResult(
        start_ts=0.0,
        first_response_ts=3.0,
        first_token_ts=3.0,
        end_ts=3.001,
        prompt_tokens=2048,
        total_tokens=130,
        token_timestamps=[3.0] * 130,
    )

    results = BenchmarkResults()
    results.add("model", 2048, 1024, 0, 1, [[result]], latency=0.0, expected_pp_tokens=2048)

    run = results.runs[0]
    assert run.tg_throughput is None
    assert run.peak_throughput is not None
    assert run.peak_throughput.mean == pytest.approx(130.0)

    rows = results._generate_rows()
    tg_row = next(row for row in rows if row["test_name"] == "tg1024")
    assert tg_row["t_s"] is None
    assert tg_row["peak_ts"] is not None


def test_block_streaming_excludes_first_observed_block_from_decode_throughput():
    first_block = [1.0] * 256
    second_block = [1.25 + (0.75 * (i + 1) / 256) for i in range(256)]

    result = RequestResult(
        start_ts=0.0,
        first_response_ts=0.9,
        first_token_ts=1.0,
        end_ts=2.01,
        prompt_tokens=2048,
        total_tokens=512,
        token_timestamps=first_block + second_block,
    )

    results = BenchmarkResults()
    results.add("model", 2048, 512, 0, 1, [[result]], latency=0.0, expected_pp_tokens=2048)

    run = results.runs[0]
    assert run.tg_throughput is not None
    assert run.tg_throughput.mean == pytest.approx(256.0)


def stream(*times):
    return RequestResult(start_ts=0, first_token_ts=times[0], end_ts=times[-1] + 1,
                         total_tokens=len(times), token_timestamps=list(times))


def test_staggered_streams_keep_total_and_measure_common_interval(tmp_path):
    results = BenchmarkResults()
    # The shared interval is (4, 5]. Include both tokens at 5, neither block at 4.
    batch = [stream(1, 2, 4, 5, 5), stream(4, 4, 4.5, 8)]
    results.add('model', 100, 5, 0, 2, [batch], 0, 100)
    run = results.runs[0]
    assert run.tg_throughput.mean == pytest.approx(6 / 7)
    assert run.first_token_spread_ms.mean == 3000
    assert run.tg_overlap_ms.mean == 1000
    assert run.tg_overlap_throughput.mean == 3
    assert run.batch_elapsed_ms.mean == 9000
    assert 'overlap t/s' not in results._generate_md_report(2)
    assert 'overlap t/s' in results._generate_md_report(2, concurrency_details=True)
    results.save_report(str(tmp_path / 'out.csv'), 'csv', 2)
    assert 'tg_overlap_throughput_mean' not in (tmp_path / 'out.csv').read_text()
    results.save_report(str(tmp_path / 'out.csv'), 'csv', 2, concurrency_details=True)
    with (tmp_path / 'out.csv').open() as f:
        tg = next(row for row in csv.DictReader(f) if row['test_name'].startswith('tg'))
    assert float(tg['tg_overlap_throughput_mean']) == 3
    assert float(tg['batch_elapsed_ms_mean']) == 9000
    results.save_report(str(tmp_path / 'out.json'), 'json', 2)
    report = json.loads((tmp_path / 'out.json').read_text())['benchmarks'][0]
    assert report['tg_overlap_throughput']['values'] == [3]
    assert report['batch_elapsed_ms']['values'] == [9000]


def test_overlap_omits_incomplete_batches_and_undefined_rates():
    results = BenchmarkResults()
    batches = [[stream(1, 2), stream(2, 3)], [stream(1, 2), stream(3, 5)],
               [stream(1, 2), RequestResult(error='failed')], [stream(1, 2)],
               [stream(1, 2), RequestResult(first_token_ts=1, end_ts=2)]]
    results.add('model', 100, 2, 0, 2, batches, 0, 100)
    run = results.runs[0]
    assert run.first_token_spread_ms.values == [1000, 2000]
    assert run.tg_overlap_ms.values == [0, 0]
    assert run.tg_overlap_throughput is None


def test_aligned_streams_match_total_and_single_requests_have_no_overlap():
    results = BenchmarkResults()
    results.add('model', 100, 3, 0, 2, [[stream(1, 2, 3), stream(1, 2, 3)]], 0, 100)
    run = results.runs[0]
    assert run.first_token_spread_ms.mean == 0
    assert run.tg_overlap_throughput.mean == run.tg_throughput.mean == 2
    results.add('model', 100, 3, 0, 1, [[stream(1, 2, 3)]], 0, 100)
    assert results.runs[1].tg_overlap_throughput is None
