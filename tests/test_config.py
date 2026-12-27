import pytest

from llama_benchy.config import BenchmarkConfig


@pytest.mark.parametrize('enabled', [False, True])
def test_concurrency_details_opt_in(monkeypatch, enabled):
    args = ['llama-benchy', '--base-url', 'http://localhost/v1', '--model', 'test-model', '--concurrency', '1', '4']
    if enabled:
        args.append('--concurrency-details')
    monkeypatch.setattr('sys.argv', args)
    assert BenchmarkConfig.from_args().concurrency_details is enabled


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
