import os
import unittest
from unittest.mock import patch

from better_ai.monitoring import observability
from better_ai.monitoring.observability import (
    ObservabilityAdapter,
    ObservabilityConfig,
    NoOpObservabilityBackend,
    collect_gpu_stats,
)


def test_noop_backend_when_disabled():
    adapter = ObservabilityAdapter(ObservabilityConfig(backend="none"))
    assert isinstance(adapter.backend, NoOpObservabilityBackend)
    adapter.start_run(config={"a": 1})
    adapter.log_metrics({"train/loss": 1.0}, step=1)
    adapter.log_artifact("/tmp/no-file")
    adapter.finish_run(status="completed")


def test_metrics_payload_shape_contains_expected_keys():
    stats = collect_gpu_stats()
    assert "gpu/memory_allocated_gb" in stats
    assert "gpu/memory_reserved_gb" in stats
    assert "gpu/utilization_pct" in stats or os.environ.get("CUDA_VISIBLE_DEVICES") == ""


def test_from_config_env_disabled_defaults_to_noop(monkeypatch):
    monkeypatch.setenv("BETTER_AI_OBSERVABILITY_BACKEND", "none")

    class Cfg:
        pass

    adapter = ObservabilityAdapter.from_config(Cfg())
    assert isinstance(adapter.backend, NoOpObservabilityBackend)


class TestGpuUtilizationSampling(unittest.TestCase):
    """Use the same adapter entry point called on each trainer step."""

    def setUp(self):
        self.adapter = ObservabilityAdapter(
            ObservabilityConfig(backend="wandb", wandb_project="test-only")
        )
        self.now = 100.0
        self.cuda_available = self.enterContext(
            patch.object(observability.torch.cuda, "is_available", return_value=True)
        )
        self.memory = self.enterContext(
            patch.object(observability.torch.cuda, "memory_allocated", return_value=1024 ** 3)
        )
        self.enterContext(
            patch.object(observability.torch.cuda, "memory_reserved", return_value=2 * 1024 ** 3)
        )
        self.enterContext(
            patch.object(observability.time, "monotonic", side_effect=lambda: self.now)
        )
        self.command = self.enterContext(
            patch.object(observability.subprocess, "check_output", return_value="42\n")
        )

    def test_multiple_steps_reuse_utilization_but_update_memory(self):
        first = self.adapter.collect_gpu_stats()
        self.assertEqual(first["gpu/utilization_pct"], 42.0)
        self.assertEqual(first["gpu/memory_allocated_gb"], 1.0)
        self.memory.return_value = 3 * 1024 ** 3
        for _ in range(100):
            self.now += 0.1
            stats = self.adapter.collect_gpu_stats()
            self.assertEqual(stats["gpu/utilization_pct"], 42.0)
            self.assertEqual(stats["gpu/memory_allocated_gb"], 3.0)
        self.assertEqual(self.command.call_count, 1)
        self.now = 159.999
        self.assertEqual(self.adapter.collect_gpu_stats()["gpu/utilization_pct"], 42.0)
        self.assertEqual(self.command.call_count, 1)
        self.now = 160.0
        self.command.return_value = "84\n"
        self.assertEqual(self.adapter.collect_gpu_stats()["gpu/utilization_pct"], 84.0)
        self.assertEqual(self.command.call_count, 2)
        self.assertEqual(self.command.call_args.kwargs["timeout"], 1.0)

    def test_timeout_is_cached_until_next_interval(self):
        self.command.side_effect = observability.subprocess.TimeoutExpired("nvidia-smi", 1.0)
        self.assertEqual(self.adapter.collect_gpu_stats()["gpu/utilization_pct"], 0.0)
        for _ in range(100):
            self.now += 0.01
            self.assertEqual(self.adapter.collect_gpu_stats()["gpu/utilization_pct"], 0.0)
        self.assertEqual(self.command.call_count, 1)
        self.command.side_effect = None
        self.command.return_value = "15\n"
        self.now = 160.0
        self.assertEqual(self.adapter.collect_gpu_stats()["gpu/utilization_pct"], 15.0)
        self.assertEqual(self.command.call_count, 2)

    def test_missing_binary_and_malformed_output_are_cached(self):
        self.command.side_effect = FileNotFoundError("nvidia-smi")
        self.assertEqual(self.adapter.collect_gpu_stats()["gpu/utilization_pct"], 0.0)
        self.assertEqual(self.adapter.collect_gpu_stats()["gpu/utilization_pct"], 0.0)
        self.assertEqual(self.command.call_count, 1)
        self.now = 160.0
        self.command.side_effect = None
        self.command.return_value = "not available"
        self.assertEqual(self.adapter.collect_gpu_stats()["gpu/utilization_pct"], 0.0)
        self.assertEqual(self.adapter.collect_gpu_stats()["gpu/utilization_pct"], 0.0)
        self.assertEqual(self.command.call_count, 2)

    def test_disabled_observability_does_not_attempt_gpu_collection(self):
        noop = ObservabilityAdapter(ObservabilityConfig(backend="none"))
        self.assertEqual(noop.collect_gpu_stats(), {})
        self.cuda_available.assert_not_called()
        self.command.assert_not_called()

    def test_cpu_fallback_does_not_spawn_subprocess(self):
        self.cuda_available.return_value = False
        stats = self.adapter.collect_gpu_stats()
        self.assertEqual(stats["gpu/utilization_pct"], 0.0)
        self.assertEqual(stats["gpu/memory_allocated_gb"], 0.0)
        self.command.assert_not_called()

    def test_new_run_gets_its_own_fresh_sample(self):
        self.assertEqual(self.adapter.collect_gpu_stats()["gpu/utilization_pct"], 42.0)
        self.command.return_value = "60\n"
        with patch.object(self.adapter.backend, "start_run"):
            self.adapter.start_run()
        self.assertEqual(self.adapter.collect_gpu_stats()["gpu/utilization_pct"], 60.0)
        self.assertEqual(self.command.call_count, 2)
