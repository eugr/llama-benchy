import numpy as np
from tabulate import tabulate
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
import json
import csv
import sys

from .client import RequestResult

# Type alias for a time series: List of [timestamp, value] pairs
TimeSeries = List[List[float]]

class BenchmarkMetric(BaseModel):
    mean: float = Field(..., description="Mean value")
    std: float = Field(..., description="Standard deviation")
    values: List[float] = Field(..., description="Raw values")

class BenchmarkMetadata(BaseModel):
    version: str = Field(..., description="Benchmark tool version")
    timestamp: str = Field(..., description="Run timestamp")
    latency_mode: str = Field(..., description="Latency measurement mode used")
    latency_ms: float = Field(..., description=" measured or assumed latency in ms")
    model: str = Field(..., description="Model name")
    prefix_caching_enabled: bool = Field(..., description="Whether prefix caching was enabled")
    max_concurrency: int = Field(..., description="Maximum concurrency level used in the suite")

class BenchmarkRun(BaseModel):
    concurrency: int = Field(..., description="Concurrency level for this run")
    context_size: int = Field(..., description="Context size (prefix tokens)")
    prompt_size: int = Field(..., description="Prompt size (tokens)")
    response_size: int = Field(..., description="Response size (tokens)")
    is_context_prefill_phase: bool = Field(..., description="Whether this was a context prefill phase run")
    
    # Metrics (using BenchmarkMetric)
    pp_throughput: Optional[BenchmarkMetric] = Field(None, description="Prefill tokens per second (total)")
    pp_req_throughput: Optional[BenchmarkMetric] = Field(None, description="Prefill tokens per second (per request)")
    tg_throughput: Optional[BenchmarkMetric] = Field(None, description="Generation tokens per second (total)")
    tg_req_throughput: Optional[BenchmarkMetric] = Field(None, description="Generation tokens per second (per request)")
    batch_elapsed_ms: Optional[BenchmarkMetric] = Field(None, description="First request start to final response completion (ms)")
    first_token_spread_ms: Optional[BenchmarkMetric] = Field(None, description="Time between first and last stream starts (ms)")
    tg_overlap_ms: Optional[BenchmarkMetric] = Field(None, description="Common generation interval (ms)")
    tg_overlap_throughput: Optional[BenchmarkMetric] = Field(None, description="Tokens per second in the common generation interval")
    peak_throughput: Optional[BenchmarkMetric] = Field(None, description="Peak generation tokens per second (total)")
    peak_req_throughput: Optional[BenchmarkMetric] = Field(None, description="Peak generation tokens per second (per request)")
    ttfr: Optional[BenchmarkMetric] = Field(None, description="Time to First Response (ms)")
    est_ppt: Optional[BenchmarkMetric] = Field(None, description="Estimated pure processing time (ms)")
    e2e_ttft: Optional[BenchmarkMetric] = Field(None, description="End-to-end Time to First Token (ms)")
    
    # List of time series, one per run (aggregated across all requests in that run)
    throughput_over_time: Optional[List[TimeSeries]] = Field(
        None, 
        description="A collection of time series data capturing the aggregated throughput over time. Each item in the list represents a sequence of [timestamp, value] pairs for a specific execution batch or iteration."
    )
    
    # List of lists of time series, one list per run, containing one time series per request
    requests_throughput_over_time: Optional[List[List[TimeSeries]]] = Field(
        None, 
        description="A collection of time series data for individual requests. Organized as a list of lists, where the outer list represents batches and the inner list contains the throughput time series for each request in that batch."
    )

class BenchmarkReport(BenchmarkMetadata):
    benchmarks: List[BenchmarkRun] = Field(..., description="List of benchmark run results")

class BenchmarkResults:
    def __init__(self):
        self.runs: List[BenchmarkRun] = []
        self.metadata: Optional[BenchmarkMetadata] = None
        self.model_name: Optional[str] = None

    def _count_tokens_after_first_timestamp(self, timestamps: List[float]) -> int:
        if len(timestamps) < 2:
            return 0

        first_ts = timestamps[0]
        return sum(1 for ts in timestamps if ts > first_ts)

    def _calculate_metric(self, values: List[float], multiplier: float = 1.0) -> Optional[BenchmarkMetric]:
        if not values:
            return None
        scaled_values = [v * multiplier for v in values]
        return BenchmarkMetric(
            mean=np.mean(values) * multiplier,
            std=np.std(values) * multiplier,
            values=scaled_values
        )

    def _calculate_peak_throughput(self, all_timestamps: List[float], window: float = 1.0, return_series: bool = False) -> Any:
        if not all_timestamps:
            return (0.0, []) if return_series else 0.0
        
        all_timestamps.sort()
        
        # If total duration is less than the window, use actual duration to calculate rate
        # This handles short bursts correctly where Peak would otherwise be < Mean
        total_duration = all_timestamps[-1] - all_timestamps[0]
        peak = 0.0
        if total_duration < window and total_duration > 0:
             peak = len(all_timestamps) / total_duration
             if not return_series:
                 return peak
             # If returning series, we should probably generate a flat series or just one point?
             # For now, let's proceed with sliding window calculation to fill the series, 
             # but use the adjusted peak if it's higher (it probably is). 
             # Actually, if duration < window, the loop below will just find max_tokens = len(all_timestamps)
             # and return len/window, which is smaller than len/duration.
             # So we must use the adjusted peak.

        max_tokens = 0
        series = []
        
        start_time = all_timestamps[0] if all_timestamps else 0

        start_idx = 0
        for end_idx, end_time in enumerate(all_timestamps):
            # Window starts at end_time - window
            while start_idx < end_idx and all_timestamps[start_idx] <= end_time - window:
                start_idx += 1
            
            # Count includes current token, so range is [start_idx, end_idx]
            current_tokens = end_idx - start_idx + 1
            if current_tokens > max_tokens:
                max_tokens = current_tokens
            
            if return_series:
                series.append([end_time - start_time, float(current_tokens) / window])
        
        calculated_peak = float(max_tokens) / window

        # If we had a short burst adjustment
        if total_duration < window and total_duration > 0:
             # Just use the adjusted peak as the result
             final_peak = peak
        else:
             final_peak = calculated_peak
             
        if return_series:
            return final_peak, series
        return final_peak

    def add(self, 
            model: str, 
            pp: int, 
            tg: int, 
            depth: int, 
            concurrency: int, 
            run_results: List[List[RequestResult]], # List of batches (one batch per run)
            latency: float, 
            expected_pp_tokens: int,
            is_context_phase: bool = False,
            save_total_throughput_timeseries: bool = False,
            save_all_throughput_timeseries: bool = False):
        
        if self.model_name is None:
            self.model_name = model

        # Aggregators
        agg_pp_speeds: List[float] = []
        agg_tg_speeds: List[float] = []
        agg_ttft_values: List[float] = []
        agg_ttfr_values: List[float] = []
        agg_est_ppt_values: List[float] = []
        agg_e2e_ttft_values: List[float] = []
        
        agg_batch_pp_throughputs: List[float] = []
        agg_batch_tg_throughputs: List[float] = []
        elapsed: List[float] = []
        spreads: List[float] = []
        overlaps: List[float] = []
        overlap_rates: List[float] = []
        agg_peak_throughputs: List[float] = []
        agg_peak_req_throughputs: List[float] = []
        
        agg_throughput_series: List[TimeSeries] = []
        agg_req_throughput_series: List[List[TimeSeries]] = []

        for batch in run_results:
            # A partial batch cannot describe the requested concurrency. Use token
            # timestamps, not role-only chunks or protocol completion times.
            complete = concurrency > 1 and len(batch) == concurrency and all(r and not r.error for r in batch)
            if complete and all(r.end_ts >= r.start_ts for r in batch):
                elapsed.append(max(r.end_ts for r in batch) - min(r.start_ts for r in batch))
            if complete and all(r.token_timestamps for r in batch):
                starts = [r.token_timestamps[0] for r in batch]
                start = max(starts)
                end = min(r.token_timestamps[-1] for r in batch)
                spreads.append(start - min(starts))
                overlaps.append(max(0.0, end - start))
                if end > start:
                    # The last stream's first block starts the clock. Count the
                    # entire final block of the first stream to finish.
                    tokens = sum(start < t <= end for r in batch for t in r.token_timestamps)
                    overlap_rates.append(tokens / (end - start))
            self._process_batch(
                batch, 
                expected_pp_tokens, 
                latency, 
                agg_pp_speeds, 
                agg_tg_speeds, 
                agg_ttft_values, 
                agg_ttfr_values, 
                agg_est_ppt_values, 
                agg_e2e_ttft_values, 
                agg_batch_pp_throughputs, 
                agg_batch_tg_throughputs,
                agg_peak_throughputs,
                agg_peak_req_throughputs,
                save_total_throughput_timeseries=save_total_throughput_timeseries,
                save_all_throughput_timeseries=save_all_throughput_timeseries,
                agg_throughput_series=agg_throughput_series,
                agg_req_throughput_series=agg_req_throughput_series
            )

        # Calculate metrics for BenchmarkRun
        run_metric_pp_throughput = self._calculate_metric(agg_batch_pp_throughputs if concurrency > 1 else agg_pp_speeds)
        run_metric_pp_req_throughput = run_metric_pp_throughput if concurrency == 1 else self._calculate_metric(agg_pp_speeds)
        
        run_metric_tg_throughput = self._calculate_metric(agg_batch_tg_throughputs if concurrency > 1 else agg_tg_speeds)
        run_metric_tg_req_throughput = run_metric_tg_throughput if concurrency == 1 else self._calculate_metric(agg_tg_speeds)

        run_metric_peak_throughput = self._calculate_metric(agg_peak_throughputs)
        run_metric_peak_req_throughput = self._calculate_metric(agg_peak_req_throughputs)

        run_metric_ttfr = self._calculate_metric(agg_ttfr_values, 1000)
        run_metric_est_ppt = self._calculate_metric(agg_est_ppt_values, 1000)
        run_metric_e2e_ttft = self._calculate_metric(agg_e2e_ttft_values, 1000)

        self.runs.append(BenchmarkRun(
            concurrency=concurrency,
            context_size=depth,
            prompt_size=pp, # Configured prompt size
            response_size=tg,
            is_context_prefill_phase=is_context_phase,
            pp_throughput=run_metric_pp_throughput,
            pp_req_throughput=run_metric_pp_req_throughput,
            tg_throughput=run_metric_tg_throughput,
            tg_req_throughput=run_metric_tg_req_throughput,
            batch_elapsed_ms=self._calculate_metric(elapsed, 1000),
            first_token_spread_ms=self._calculate_metric(spreads, 1000),
            tg_overlap_ms=self._calculate_metric(overlaps, 1000),
            tg_overlap_throughput=self._calculate_metric(overlap_rates),
            peak_throughput=run_metric_peak_throughput,
            peak_req_throughput=run_metric_peak_req_throughput,
            ttfr=run_metric_ttfr,
            est_ppt=run_metric_est_ppt,
            e2e_ttft=run_metric_e2e_ttft,
            throughput_over_time=agg_throughput_series if save_total_throughput_timeseries else None,
            requests_throughput_over_time=agg_req_throughput_series if save_all_throughput_timeseries else None
        ))

    def _process_batch(self, 
                       results: List[RequestResult], 
                       expected_pp_tokens: int, 
                       latency: float,
                       agg_pp_speeds: List[float],
                       agg_tg_speeds: List[float],
                       agg_ttft_values: List[float],
                       agg_ttfr_values: List[float],
                       agg_est_ppt_values: List[float],
                       agg_e2e_ttft_values: List[float],
                       agg_batch_pp_throughputs: List[float],
                       agg_batch_tg_throughputs: List[float],
                       agg_peak_throughputs: List[float],
                       agg_peak_req_throughputs: List[float],
                       save_total_throughput_timeseries: bool = False,
                       save_all_throughput_timeseries: bool = False,
                       agg_throughput_series: Optional[List[TimeSeries]] = None,
                       agg_req_throughput_series: Optional[List[List[TimeSeries]]] = None):
        
        valid_results = [r for r in results if r and not r.error]
        if not valid_results:
            return

        batch_prompt_tokens = 0
        batch_gen_tokens = 0
        
        start_times = []
        end_times = []
        first_token_times = []
        last_token_times = []
        
        # Collect all token timestamps for peak calculation
        all_token_timestamps = []
        
        batch_req_series = []

        for res in valid_results:
            start_times.append(res.start_ts)
            end_times.append(res.end_ts)
            all_token_timestamps.extend(res.token_timestamps)
            
            if save_all_throughput_timeseries:
                if res.token_timestamps:
                    # Calculate per-request throughput series
                    peak, series = self._calculate_peak_throughput(res.token_timestamps, return_series=True)
                    batch_req_series.append(series)
                    agg_peak_req_throughputs.append(peak)
                else:
                    batch_req_series.append([])
            elif res.token_timestamps:
                 peak = self._calculate_peak_throughput(res.token_timestamps, return_series=False)
                 agg_peak_req_throughputs.append(peak)

            if res.token_timestamps:
                last_token_times.append(res.token_timestamps[-1])
            elif res.end_ts:
                # Fallback if no timestamps recorded but request finished
                last_token_times.append(res.end_ts)
            
            # Use reported usage if available and reasonable, else expected
            prompt_tokens = expected_pp_tokens
            if res.prompt_tokens > 0:
                diff = abs(res.prompt_tokens - expected_pp_tokens)
                if diff < expected_pp_tokens * 0.2:
                    prompt_tokens = res.prompt_tokens
            
            batch_prompt_tokens += prompt_tokens
            batch_gen_tokens += res.total_tokens

            # Metrics Calculation
            ttft = 0.0
            e2e_ttft = 0.0
            ttfr = 0.0
            est_ppt = 0.0
            
            if res.first_response_ts:
                ttfr = res.first_response_ts - res.start_ts
                agg_ttfr_values.append(ttfr)
            
            if res.first_token_ts:
                first_token_times.append(res.first_token_ts)
                e2e_ttft = res.first_token_ts - res.start_ts
                ttft = max(0, e2e_ttft - latency)
                est_ppt = max(0, ttfr - latency)

                agg_e2e_ttft_values.append(e2e_ttft)
                agg_ttft_values.append(ttft)
                agg_est_ppt_values.append(est_ppt)

            # Individual Speeds
            if est_ppt > 0:
                pp_speed = prompt_tokens / est_ppt
                agg_pp_speeds.append(pp_speed)
            
            if res.total_tokens > 1 and len(res.token_timestamps) > 1:
                decode_time = res.token_timestamps[-1] - res.token_timestamps[0]
                decode_tokens = self._count_tokens_after_first_timestamp(res.token_timestamps)
                if decode_time > 0 and decode_tokens > 0:
                    tg_speed = decode_tokens / decode_time
                    agg_tg_speeds.append(tg_speed)
        
        if save_all_throughput_timeseries and agg_req_throughput_series is not None:
             agg_req_throughput_series.append(batch_req_series)

        # Batch-Level Throughput
        if start_times and end_times and first_token_times:
            min_start = min(start_times)
            max_end = max(end_times)
            
            max_first_token = max(first_token_times)
            pp_duration = max_first_token - min_start
            
            if pp_duration > 0:
                batch_pp_throughput = batch_prompt_tokens / pp_duration
                agg_batch_pp_throughputs.append(batch_pp_throughput)
            
            min_first_token = min(first_token_times)
            
            # Use max(last_token_times) instead of max(end_times) to remove protocol overhead (headers, [DONE], etc)
            # This makes the throughput metric purely about token generation speed.
            max_last_token = max(last_token_times) if last_token_times else max_end
            tg_duration = max_last_token - min_first_token
            
            if tg_duration > 0:
                observed_decode_tokens = sum(
                    self._count_tokens_after_first_timestamp(r.token_timestamps)
                    for r in valid_results
                )
                if observed_decode_tokens > 0:
                    batch_tg_throughput = observed_decode_tokens / tg_duration
                    agg_batch_tg_throughputs.append(batch_tg_throughput)

        if all_token_timestamps:
            res = self._calculate_peak_throughput(all_token_timestamps, return_series=save_total_throughput_timeseries)
            if save_total_throughput_timeseries:
                peak, series = res
                agg_peak_throughputs.append(peak)
                if agg_throughput_series is not None:
                    agg_throughput_series.append(series)
            else:
                agg_peak_throughputs.append(res)


    def _generate_rows(self) -> List[Dict[str, Any]]:
        rows = []
        for run in self.runs:
            c_suffix = ""
            if self.metadata and self.metadata.max_concurrency > 1:
                c_suffix = f" (c{run.concurrency})"

            if run.is_context_prefill_phase:
                # Context Phase Prompt Processing
                if run.pp_throughput:
                    rows.append({
                        "model": self.model_name or "Unknown",
                        "test_name": f"ctx_pp @ d{run.context_size}{c_suffix}",
                        "t_s": run.pp_throughput,
                        "t_s_req": run.pp_req_throughput,
                        "peak_ts": None,
                        "peak_ts_req": None,
                        "ttfr": run.ttfr,
                        "est_ppt": run.est_ppt,
                        "e2e_ttft": run.e2e_ttft
                    })
                
                # Context Phase Token Generation
                if run.tg_throughput or run.peak_throughput:
                    rows.append({
                        "model": self.model_name or "Unknown",
                        "test_name": f"ctx_tg @ d{run.context_size}{c_suffix}",
                        "elapsed": run.batch_elapsed_ms,
                        "spread": run.first_token_spread_ms,
                        "overlap": run.tg_overlap_ms,
                        "overlap_ts": run.tg_overlap_throughput,
                        "t_s": run.tg_throughput,
                        "t_s_req": run.tg_req_throughput,
                        "peak_ts": run.peak_throughput,
                        "peak_ts_req": run.peak_req_throughput,
                        "ttfr": None,
                        "est_ppt": None,
                        "e2e_ttft": None
                    })
            else:
                # Standard Phase
                d_suffix = f" @ d{run.context_size}" if run.context_size > 0 else ""
                
                # Prompt Processing
                if run.pp_throughput:
                    rows.append({
                        "model": self.model_name or "Unknown",
                        "test_name": f"pp{run.prompt_size}{d_suffix}{c_suffix}",
                        "t_s": run.pp_throughput,
                        "t_s_req": run.pp_req_throughput,
                        "peak_ts": None,
                        "peak_ts_req": None,
                        "ttfr": run.ttfr,
                        "est_ppt": run.est_ppt,
                        "e2e_ttft": run.e2e_ttft
                    })
                
                # Token Generation
                if run.tg_throughput or run.peak_throughput:
                    rows.append({
                        "model": self.model_name or "Unknown",
                        "test_name": f"tg{run.response_size}{d_suffix}{c_suffix}",
                        "elapsed": run.batch_elapsed_ms,
                        "spread": run.first_token_spread_ms,
                        "overlap": run.tg_overlap_ms,
                        "overlap_ts": run.tg_overlap_throughput,
                        "t_s": run.tg_throughput,
                        "t_s_req": run.tg_req_throughput,
                        "peak_ts": run.peak_throughput,
                        "peak_ts_req": run.peak_req_throughput,
                        "ttfr": None,
                        "est_ppt": None,
                        "e2e_ttft": None
                    })
        return rows

    def _generate_md_report(self, concurrency: int, concurrency_details: bool = False) -> str:
        rows = self._generate_rows()
        if not rows:
            return "No results collected. Check if the model is generating tokens."

        def fmt(metric: Optional[BenchmarkMetric]) -> str:
            if metric is None:
                return ""
            return f"{metric.mean:.2f} ± {metric.std:.2f}"
            
        data = [[
            row["model"], 
            row["test_name"], 
            fmt(row["t_s"]), 
            fmt(row["t_s_req"]), 
            fmt(row["peak_ts"]),
            fmt(row["peak_ts_req"]),
            fmt(row["ttfr"]), 
            fmt(row["est_ppt"]), 
            fmt(row["e2e_ttft"])
        ] for row in rows]

        ts_header = "t/s (total)" if concurrency > 1 else "t/s"
        headers = ["model", "test", ts_header, "t/s (req)", "peak t/s", "peak t/s (req)", "ttfr (ms)", "est_ppt (ms)", "e2e_ttft (ms)"]
        
        if concurrency == 1:
            data = [[
                row["model"], 
                row["test_name"], 
                fmt(row["t_s"]),
                fmt(row["peak_ts"]),
                fmt(row["ttfr"]), 
                fmt(row["est_ppt"]), 
                fmt(row["e2e_ttft"])
            ] for row in rows]
            headers = ["model", "test", ts_header, "peak t/s", "ttfr (ms)", "est_ppt (ms)", "e2e_ttft (ms)"]

        if concurrency > 1 and concurrency_details:
            headers.extend(["batch (ms)", "start spread (ms)", "overlap (ms)", "overlap t/s"])
            for values, row in zip(data, rows):
                values.extend(fmt(row.get(k)) for k in ("elapsed", "spread", "overlap", "overlap_ts"))
        return tabulate(data, headers=headers, tablefmt="pipe", colalign=("left",) + ("right",) * (len(headers) - 1))

    def save_report(self, filename: Optional[str], format: str, concurrency: int = 1, concurrency_details: bool = False):
        msg = ""
        if filename:
            msg += f"Saving results to {filename} in {format.upper()} format...\n"
        else:            
            msg += f"Printing results in {format.upper()} format:\n"

        print(f"{msg}\n")

        if format == "md":
            output = self._generate_md_report(concurrency, concurrency_details)
            if filename:
                with open(filename, "w") as f:
                    f.write(output)
            else:
                 print("\n" + output)
        
        elif format == "json":
            output_data = {}
            # Flatten metadata if present
            if self.metadata:
                output_data.update(self.metadata.model_dump())
            
            # Serialize runs
            output_data["benchmarks"] = [run.model_dump() for run in self.runs]
            
            json_str = json.dumps(output_data, indent=2)
            
            if filename:
                 with open(filename, "w") as f:
                     f.write(json_str)
            else:
                 print(json_str)
        
        elif format == "csv":
             rows = self._generate_rows()
             csv_rows = []
             headers = ["model", "test_name", "t_s_mean", "t_s_std", "t_s_req_mean", "t_s_req_std", "peak_ts_mean", "peak_ts_std", "peak_ts_req_mean", "peak_ts_req_std", "ttfr_mean", "ttfr_std", "est_ppt_mean", "est_ppt_std", "e2e_ttft_mean", "e2e_ttft_std"]
             
             extra = ("batch_elapsed_ms", "first_token_spread_ms", "tg_overlap_ms", "tg_overlap_throughput") if concurrency > 1 and concurrency_details else ()
             headers.extend(f"{field}_{suffix}" for field in extra for suffix in ("mean", "std"))
             for r in rows:
                 row = {
                     "model": r["model"],
                     "test_name": r["test_name"],
                     "t_s_mean": r["t_s"].mean if r["t_s"] else None,
                     "t_s_std": r["t_s"].std if r["t_s"] else None,
                     "t_s_req_mean": r["t_s_req"].mean if r["t_s_req"] else None,
                     "t_s_req_std": r["t_s_req"].std if r["t_s_req"] else None,
                     "peak_ts_mean": r["peak_ts"].mean if r["peak_ts"] else None,
                     "peak_ts_std": r["peak_ts"].std if r["peak_ts"] else None,
                     "peak_ts_req_mean": r["peak_ts_req"].mean if r["peak_ts_req"] else None,
                     "peak_ts_req_std": r["peak_ts_req"].std if r["peak_ts_req"] else None,
                     "ttfr_mean": r["ttfr"].mean if r["ttfr"] else None,
                     "ttfr_std": r["ttfr"].std if r["ttfr"] else None,
                     "est_ppt_mean": r["est_ppt"].mean if r["est_ppt"] else None,
                     "est_ppt_std": r["est_ppt"].std if r["est_ppt"] else None,
                     "e2e_ttft_mean": r["e2e_ttft"].mean if r["e2e_ttft"] else None,
                     "e2e_ttft_std": r["e2e_ttft"].std if r["e2e_ttft"] else None,
                 }
                 for field, key in zip(extra, ("elapsed", "spread", "overlap", "overlap_ts")):
                     metric = r.get(key)
                     row[field + "_mean"] = metric.mean if metric else None
                     row[field + "_std"] = metric.std if metric else None
                 csv_rows.append(row)
             
             if filename:
                 with open(filename, "w", newline="") as f:
                      writer = csv.DictWriter(f, fieldnames=headers)
                      writer.writeheader()
                      writer.writerows(csv_rows)
             else:
                 writer = csv.DictWriter(sys.stdout, fieldnames=headers)
                 writer.writeheader()
                 writer.writerows(csv_rows)
