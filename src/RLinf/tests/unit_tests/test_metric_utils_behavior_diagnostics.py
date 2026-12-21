import torch

from rlinf.utils.behavior_diagnostics import merge_behavior_metrics_into_eval
from rlinf.utils.metric_utils import compute_evaluate_metrics


def test_compute_evaluate_metrics_ignores_behavior_internal_keys():
    metrics = compute_evaluate_metrics(
        [
            {"__behavior_summary__": {"episode_count": 1}},
            {"success_once": torch.tensor([1.0, 0.0])},
        ]
    )

    assert metrics["num_trajectories"] == 2
    assert metrics["success_once"] == 0.5


def test_compute_evaluate_metrics_returns_count_when_only_internal_keys():
    metrics = compute_evaluate_metrics(
        [{"__behavior_summary__": {"episode_count": 1}}]
    )

    assert metrics == {"num_trajectories": 0}


def test_merge_behavior_metrics_into_eval_adds_behavior_metrics(tmp_path):
    cfg = {
        "runner": {"logger": {"log_path": str(tmp_path)}},
        "behavior_diagnostics": {
            "output_dir": str(tmp_path / "behavior_diagnostics")
        },
    }
    eval_metrics = {"success_once": 0.5}
    merged = merge_behavior_metrics_into_eval(
        cfg,
        eval_metrics,
        [
            {
                "__behavior_summary__": {
                    "episode_count": 2,
                    "metric_values": {
                        "action_delta_mean": [1.0, 3.0],
                        "low_motion_failure": [0.0, 1.0],
                    },
                    "latencies_s": [0.1, 0.3],
                    "outcome_metric_values": {
                        "success": {
                            "action_delta_mean": [1.0],
                            "low_motion_failure": [0.0],
                        },
                        "failure": {
                            "action_delta_mean": [3.0],
                            "low_motion_failure": [1.0],
                        },
                    },
                    "outcome_latencies_s": {
                        "success": [0.1],
                        "failure": [0.3],
                    },
                    "outcome_episode_counts": {
                        "success": 1,
                        "failure": 1,
                    },
                }
            }
        ],
    )

    assert merged["success_once"] == 0.5
    assert merged["behavior/action_delta_mean"] == 2.0
    assert merged["behavior/low_motion_failure_rate"] == 0.5
    assert merged["behavior/inference_latency_mean"] == 0.2
    assert merged["behavior/success/action_delta_mean"] == 1.0
    assert merged["behavior/failure/action_delta_mean"] == 3.0
    summary_path = tmp_path / "behavior_diagnostics" / "summary.json"
    assert summary_path.exists()
    summary = __import__("json").loads(summary_path.read_text())
    assert summary["outcome_episode_counts"] == {"success": 1, "failure": 1}
