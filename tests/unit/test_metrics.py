import json
from dataclasses import replace

from prometheus_client.parser import text_string_to_metric_families

from forkserve.engine.types import EngineStats, StepTrace
from forkserve.metrics.metrics import Metrics
from forkserve.metrics.trace import TraceWriter


def snapshot():
    return EngineStats(1, 5, 10, 4, 2, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0, None)


def samples(metrics):
    families = text_string_to_metric_families(metrics.render().decode())
    return {sample.name: sample.value for family in families for sample in family.samples}


def test_metrics_are_private_monotone_and_update_gauges():
    metrics = Metrics()
    metrics.observe_stats(snapshot())
    metrics.observe_stats(replace(snapshot(), steps=0, running=8))
    metrics.observe_ttft(0.2)
    metrics.observe_inter_token(0.1)
    values = samples(metrics)
    assert values["forkserve_steps_total"] == 1
    assert values["forkserve_running"] == 8
    assert values["forkserve_prefix_cache_hit_rate"] == 0.4
    assert values["forkserve_ttft_seconds_count"] == 1
    assert values["forkserve_inter_token_seconds_count"] == 1
    assert samples(Metrics())["forkserve_steps_total"] == 0


def test_trace_append_and_context_manager(tmp_path):
    path = tmp_path / "trace.jsonl"
    trace = StepTrace(1, 2, 3, 4, 5, 6, 7, 8, 0.25)
    for _ in range(2):
        with TraceWriter(path) as writer:
            writer.write(trace)
        writer.close()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 2
    assert records[0]["cow_copies"] == 6
    assert records[1]["seconds"] == 0.25
