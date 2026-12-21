"""Appendix B.1/H.8 post-training scoring of task/video JSONL records."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from statistics import fmean

if not __package__:
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / "scripts"), str(root / "src/RLinf")]

from model.rubrics import direct_score_mean
from utils.video_utils import load_video_frames, retained_frame_indices


async def evaluate(manifest: Path, scorer):
    """Use original LIBERO-Goal rollouts, one frame per control step."""
    rows = []
    for line_no, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        task = record["task"]
        if not isinstance(task, str) or not task.strip():
            raise ValueError(f"Missing task on line {line_no}")
        frames = load_video_frames(str(manifest.parent / record["video"]))
        if not frames:
            raise ValueError(f"Empty video on line {line_no}")
        selected = [frames[i].convert("RGB").resize((512, 512))
                    for i in retained_frame_indices(len(frames), 0.25)]
        scores, _, reason, _ = await scorer.score_async_evolved(
            selected, task, {}, send_as_video=True, return_reason=True, direct=True,
        )
        if scores is None:
            raise RuntimeError(f"Judge failure on line {line_no}: {reason}")
        rows.append({"video": record["video"], "task": task, "scores": scores,
                     "vlm_score": direct_score_mean(scores)})
    if not rows:
        raise ValueError("No videos to evaluate")
    return {"model": scorer.model, "episodes": rows,
            "vlm_score": fmean(row["vlm_score"] for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSONL with task and video fields")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Provider ID for the post-training judge")
    args = parser.parse_args()
    if args.output.resolve() == args.manifest.resolve():
        parser.error("choose an output separate from the input")
    from rlinf.algorithms.rewards.rubrics import VLMScorer

    scorer = VLMScorer(api_base=os.environ["VLM_API_BASE"], api_key=os.environ["VLM_API_KEY"],
                       model=args.model, temperature=0.0)
    results = asyncio.run(evaluate(args.manifest, scorer))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
