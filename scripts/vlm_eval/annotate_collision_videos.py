#!/usr/bin/env python3
"""Annotate LIBERO collision eval videos with collision-event text overlays."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import textwrap
from typing import Any

import imageio.v2 as imageio
import numpy as np


TYPE_COLORS = {
    "robot": (64, 160, 255),
    "operable": (80, 220, 120),
    "fixture": (255, 190, 64),
    "inoperable": (255, 96, 96),
}


FONT_5X7 = {
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "_": ["00000", "00000", "00000", "00000", "00000", "00000", "11111"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
    "/": ["00001", "00010", "00100", "01000", "10000", "00000", "00000"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    "[": ["01110", "01000", "01000", "01000", "01000", "01000", "01110"],
    "]": ["01110", "00010", "00010", "00010", "00010", "00010", "01110"],
    "<": ["00010", "00100", "01000", "10000", "01000", "00100", "00010"],
    ">": ["01000", "00100", "00010", "00001", "00010", "00100", "01000"],
}


def _add_glyphs() -> None:
    raw = {
        "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
        "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
        "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
        "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
        "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
        "5": ["11111", "10000", "10000", "11110", "00001", "00001", "11110"],
        "6": ["01110", "10000", "10000", "11110", "10001", "10001", "01110"],
        "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
        "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
        "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
        "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
        "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
        "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
        "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
        "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
        "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
        "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
        "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
        "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
        "J": ["00111", "00010", "00010", "00010", "00010", "10010", "01100"],
        "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
        "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
        "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
        "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
        "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
        "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
        "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
        "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
        "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
        "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
        "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
        "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
        "W": ["10001", "10001", "10001", "10101", "10101", "10101", "01010"],
        "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
        "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
        "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    }
    FONT_5X7.update(raw)


_add_glyphs()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create annotated collision videos from RLinf collision_eval output."
    )
    parser.add_argument(
        "path",
        help=(
            "Path to a run log dir, collision_eval dir, or collisions.jsonl. "
            "Example: /path/to/rubrics4vla/logs/20260422-16:39:49"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Default: <collision_eval>/annotated_videos",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=16,
        help="Show each collision event for +/- this many frames around its step.",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=5,
        help="Maximum collision-event lines displayed at once.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Annotate only the first N records.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing annotated videos.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.25,
        help="Uniform scale factor for output video. Default: 1.25",
    )
    return parser.parse_args()


def resolve_paths(path_arg: str, output_dir: str | None) -> tuple[Path, Path, Path]:
    path = Path(path_arg).expanduser().resolve()
    if path.is_file():
        jsonl_path = path
        collision_dir = path.parent
    elif (path / "collisions.jsonl").exists():
        collision_dir = path
        jsonl_path = path / "collisions.jsonl"
    elif (path / "collision_eval" / "collisions.jsonl").exists():
        collision_dir = path / "collision_eval"
        jsonl_path = collision_dir / "collisions.jsonl"
    else:
        raise FileNotFoundError(f"Cannot find collisions.jsonl from {path}")

    out_dir = Path(output_dir).expanduser().resolve() if output_dir else collision_dir / "annotated_videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    return jsonl_path, out_dir, collision_dir


def resolve_video_path(video_path: Path, collision_dir: Path) -> Path:
    if video_path.exists():
        return video_path

    run_dir = collision_dir.parent
    parts = list(video_path.parts)
    if run_dir.name in parts:
        idx = parts.index(run_dir.name)
        candidate = run_dir.joinpath(*parts[idx + 1 :])
        if candidate.exists():
            return candidate

    return video_path


def output_stem(record: dict[str, Any], video_path: Path) -> str:
    artifact_group = record.get("artifact_group")
    env_id = record.get("env_id")
    episode_index = record.get("episode_index")
    if artifact_group is not None and env_id is not None and episode_index is not None:
        return f"{artifact_group}_env{env_id}_ep{episode_index}"
    return video_path.stem


def load_records(jsonl_path: Path, limit: int | None) -> list[dict[str, Any]]:
    records = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            records.append(json.loads(line))
            if limit is not None and len(records) >= limit:
                break
    return records


def event_text(event: dict[str, Any]) -> str:
    return (
        f"s{event.get('step')}: "
        f"{event.get('body1')}[{event.get('body1_type')}] "
        f"<-> {event.get('body2')}[{event.get('body2_type')}]"
    )


def group_events(events: list[dict[str, Any]], fps: int, window: int) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        try:
            step = int(event.get("step", 0))
        except (TypeError, ValueError):
            continue
        start = max(0, step - window)
        end = step + window
        for frame_idx in range(start, end + 1):
            grouped[frame_idx].append(event)
    return grouped


def draw_rect(frame: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int], alpha: float = 0.65) -> None:
    h, w = frame.shape[:2]
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    if x0 >= x1 or y0 >= y1:
        return
    overlay = np.asarray(color, dtype=np.float32)
    region = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (region * (1.0 - alpha) + overlay * alpha).astype(np.uint8)


def draw_text(frame: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int], scale: int = 1) -> None:
    text = text.upper()
    cursor_x = x
    for char in text:
        glyph = FONT_5X7.get(char, FONT_5X7[" "])
        for row_idx, row in enumerate(glyph):
            for col_idx, bit in enumerate(row):
                if bit == "1":
                    yy0 = y + row_idx * scale
                    xx0 = cursor_x + col_idx * scale
                    frame[yy0 : yy0 + scale, xx0 : xx0 + scale] = color
        cursor_x += 6 * scale


def event_has_type(event: dict[str, Any], type_name: str) -> bool:
    return event.get("body1_type") == type_name or event.get("body2_type") == type_name


def split_event_lines(
    events: list[dict[str, Any]],
    max_lines: int,
    chars_per_line: int,
) -> tuple[list[str], list[str]]:
    normal_events = [event for event in events if not event_has_type(event, "inoperable")]
    inoperable_events = [event for event in events if event_has_type(event, "inoperable")]
    left = summarize_events(normal_events, max_lines=max_lines, chars_per_line=chars_per_line)
    right = summarize_events(
        inoperable_events, max_lines=max_lines, chars_per_line=chars_per_line
    )
    return left, right


def summarize_events(
    events: list[dict[str, Any]], max_lines: int, chars_per_line: int
) -> list[str]:
    lines = []
    for event in events[:max_lines]:
        text = event_text(event)
        wrapped = textwrap.wrap(text, width=max(12, chars_per_line))
        lines.extend(wrapped)
        if len(lines) >= max_lines:
            break
    if len(events) > max_lines:
        lines.append(f"... +{len(events) - max_lines} more")
    return lines[:max_lines]


def extend_with_sidebar(frame: np.ndarray, sidebar_width: int = 360) -> np.ndarray:
    h, w = frame.shape[:2]
    canvas = np.zeros((h, w + sidebar_width, 3), dtype=np.uint8)
    canvas[:, :w] = frame
    return canvas


def draw_sidebar_panel(
    canvas: np.ndarray,
    original_width: int,
    title: str,
    left_lines: list[str],
    right_lines: list[str] | None = None,
) -> None:
    h, w = canvas.shape[:2]
    x0 = original_width
    draw_rect(canvas, x0, 0, w, h, (0, 0, 0), alpha=1.0)
    panel_w = w - x0
    scale = 1
    line_h = 9 * scale
    right_lines = right_lines or []
    has_right = bool(right_lines)
    gap = 16
    left_w = panel_w // 2 - gap if has_right else panel_w - 24
    right_w = panel_w - left_w - gap - 24 if has_right else 0
    left_chars = max(10, left_w // (6 * scale))
    right_chars = max(10, right_w // (6 * scale)) if has_right else 0
    title_lines = textwrap.wrap(title, width=max(10, (panel_w - 24) // (6 * scale))) or [title]
    y = 12
    for title_line in title_lines:
        draw_text(canvas, title_line, x0 + 12, y, (255, 255, 255), scale=scale)
        y += line_h
    y += 6

    if has_right:
        draw_text(canvas, "NORMAL", x0 + 12, y, (180, 220, 255), scale=scale)
        draw_text(
            canvas,
            "INOPERABLE",
            x0 + 12 + left_w + gap,
            y,
            (255, 120, 120),
            scale=scale,
        )
        y += line_h

    left_x = x0 + 12
    right_x = x0 + 12 + left_w + gap
    left_y = y
    right_y = y

    for line in left_lines:
        for wrapped_line in textwrap.wrap(line, width=left_chars) or [line]:
            if left_y + 7 * scale > h - 8:
                draw_text(canvas, "...", left_x, left_y, (255, 235, 160), scale=scale)
                break
            draw_text(canvas, wrapped_line, left_x, left_y, (255, 235, 160), scale=scale)
            left_y += line_h

    if has_right:
        for line in right_lines:
            for wrapped_line in textwrap.wrap(line, width=right_chars) or [line]:
                if right_y + 7 * scale > h - 8:
                    draw_text(canvas, "...", right_x, right_y, (255, 120, 120), scale=scale)
                    return
                draw_text(canvas, wrapped_line, right_x, right_y, (255, 120, 120), scale=scale)
                right_y += line_h


def resize_nearest(frame: np.ndarray, scale: float) -> np.ndarray:
    if scale <= 1.0:
        return frame
    h, w = frame.shape[:2]
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    y_idx = np.clip((np.arange(new_h) / scale).astype(int), 0, h - 1)
    x_idx = np.clip((np.arange(new_w) / scale).astype(int), 0, w - 1)
    return frame[y_idx][:, x_idx]


def annotate_record(
    record: dict[str, Any],
    collision_dir: Path,
    out_dir: Path,
    window: int,
    max_lines: int,
    overwrite: bool,
    scale: float,
) -> Path | None:
    video_path = resolve_video_path(
        Path(record.get("video_path", "")).expanduser(),
        collision_dir=collision_dir,
    )
    if not video_path.exists():
        print(f"[skip] missing video: {video_path}")
        return None

    out_path = out_dir / f"{output_stem(record, video_path)}.annotated{video_path.suffix}"
    if out_path.exists() and not overwrite:
        print(f"[skip] exists: {out_path}")
        return out_path

    events = record.get("collision_events", [])
    reader = imageio.get_reader(str(video_path), "ffmpeg")
    meta = reader.get_meta_data()
    fps = int(round(meta.get("fps", 10))) or 10
    grouped = group_events(events, fps=fps, window=window)

    writer = imageio.get_writer(str(out_path), fps=fps, codec="libx264", quality=8)
    try:
        for idx, frame in enumerate(reader):
            frame = np.asarray(frame).copy()
            original_w = frame.shape[1]
            frame = extend_with_sidebar(frame, sidebar_width=640)
            title = (
                f"task={record.get('task_id')} success={record.get('success')} "
                f"collisions={record.get('collision_count')}"
            )
            active = grouped.get(idx, [])
            if active:
                panel_chars = max(12, (640 // 2 - 40) // 12)
                left_lines, right_lines = split_event_lines(
                    active, max_lines=max_lines, chars_per_line=panel_chars
                )
                draw_sidebar_panel(
                    frame,
                    original_width=original_w,
                    title=f"COLLISION {title}",
                    left_lines=left_lines,
                    right_lines=right_lines,
                )
            else:
                draw_sidebar_panel(
                    frame,
                    original_width=original_w,
                    title=title,
                    left_lines=["no active collision event in current window"],
                )
            frame = resize_nearest(frame, scale=scale)
            writer.append_data(frame)
    finally:
        reader.close()
        writer.close()

    print(f"[ok] {out_path}")
    return out_path


def main() -> None:
    args = parse_args()
    jsonl_path, out_dir, collision_dir = resolve_paths(args.path, args.output_dir)
    records = load_records(jsonl_path, args.limit)
    print(f"Loaded {len(records)} records from {jsonl_path}")
    print(f"Writing annotated videos to {out_dir}")
    for record in records:
        annotate_record(
            record,
            collision_dir=collision_dir,
            out_dir=out_dir,
            window=args.window,
            max_lines=args.max_lines,
            overwrite=args.overwrite,
            scale=args.scale,
        )


if __name__ == "__main__":
    main()
