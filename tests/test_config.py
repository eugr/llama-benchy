import pytest

from llama_benchy.config import BenchmarkConfig


def test_parse_extra_body_accepts_repeated_key_value_entries():
    extra = BenchmarkConfig._parse_extra_body([
        "min_tokens=1024",
        "ignore_eos=true",
        "temperature=0",
    ])

    assert extra == {
        "min_tokens": 1024,
        "ignore_eos": True,
        "temperature": 0,
    }


def test_parse_extra_body_accepts_aiperf_style_comma_separated_entries():
    extra = BenchmarkConfig._parse_extra_body([
        "max_tokens:1024,min_tokens:1024,ignore_eos:true",
    ])

    assert extra == {
        "max_tokens": 1024,
        "min_tokens": 1024,
        "ignore_eos": True,
    }


def test_parse_extra_body_rejects_entries_without_separator():
    with pytest.raises(ValueError):
        BenchmarkConfig._parse_extra_body(["ignore_eos"])


@pytest.mark.parametrize(
    "args",
    [
        ["--runs", "0"],
        ["--runs", "-1"],
        ["--concurrency", "1", "0"],
        ["--concurrency", "-1"],
    ],
)
def test_reject_empty_benchmark_batches(monkeypatch, capsys, args):
    monkeypatch.setattr(
        "sys.argv", ["llama-benchy", "--base-url", "http://localhost", "--model", "test", *args]
    )
    with pytest.raises(SystemExit) as exc:
        BenchmarkConfig.from_args()
    assert exc.value.code == 2
    assert args[0] in capsys.readouterr().err


def test_allow_single_run_without_warmup(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "llama-benchy", "--base-url", "http://localhost", "--model", "test",
            "--runs", "1", "--concurrency", "1", "2", "--warmup-runs", "0",
        ],
    )
    config = BenchmarkConfig.from_args()
    assert config.num_runs == 1
    assert config.concurrency_levels == [1, 2]
    assert config.warmup_runs == 0
