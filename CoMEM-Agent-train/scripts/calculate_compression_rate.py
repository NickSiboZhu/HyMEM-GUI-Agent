#!/usr/bin/env python3
"""
Calculate memory compression rates for CoMEM and discrete distillation.

Modes:
1) continuous:
   raw trajectory tokens -> fixed continuous tokens (e.g., 8)
2) discrete_distill:
   retrieve top-k trajectories -> LLM distills high-level guidance text
   compare raw retrieved tokens vs distilled guidance tokens
3) discrete_rough:
   retrieve top-k trajectories -> estimate distilled guidance length by
   a fixed word-count range (e.g., 80-100 words)
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import math
import os
import sys
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from openai import OpenAI
from PIL import Image
from transformers import AutoProcessor


DEFAULT_IM_START_TOKEN = "<|im_start|>"
DEFAULT_IM_END_TOKEN = "<|im_end|>"
DEFAULT_IMAGE_TOKEN = "<|image_pad|>"


REPO_ROOT = Path(__file__).resolve().parents[2]
INFERENCE_ROOT = REPO_ROOT / "CoMEM-Agent-Inference"
if not INFERENCE_ROOT.is_dir():
    raise FileNotFoundError(f"Could not find CoMEM-Agent-Inference at {INFERENCE_ROOT}")
if str(INFERENCE_ROOT) not in sys.path:
    sys.path.insert(0, str(INFERENCE_ROOT))

from memory.experience_memory import Memory  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calculate memory compression rates.")
    parser.add_argument(
        "--mode",
        type=str,
        default="continuous",
        choices=["continuous", "discrete_distill", "discrete_rough"],
        help="Compression mode.",
    )
    parser.add_argument(
        "--trajectory_dir",
        type=str,
        required=True,
        help="Root directory containing trajectory files.",
    )
    parser.add_argument(
        "--model_id",
        type=str,
        required=True,
        help="Processor model id/path (e.g., Qwen/Qwen2.5-VL-7B-Instruct).",
    )
    parser.add_argument(
        "--file_suffix",
        type=str,
        default=".jsonl",
        help="Trajectory file suffix to scan (default: .jsonl).",
    )
    parser.add_argument(
        "--max_pixels",
        type=int,
        default=1280 * 28 * 28,
        help="Maximum pixels used before tokenization (matches training resize behavior).",
    )
    parser.add_argument(
        "--max_files",
        type=int,
        default=None,
        help="Optional max number of query files to process.",
    )
    parser.add_argument(
        "--path_contains",
        type=str,
        default=None,
        help="Optional path segment filter (e.g., 'success' keeps only files under /success/).",
    )
    parser.add_argument(
        "--exclude_path_contains",
        type=str,
        default=None,
        help="Optional path substring to exclude from file list.",
    )

    # Continuous-memory settings
    parser.add_argument(
        "--compressed_tokens",
        type=int,
        default=8,
        help="Target compressed tokens per trajectory for continuous mode.",
    )

    # Discrete-distillation settings
    parser.add_argument(
        "--similar_num",
        type=int,
        default=10,
        help="Number of retrieved trajectories per query for discrete distillation.",
    )
    parser.add_argument(
        "--discrete_memory_max_actions",
        type=int,
        default=8,
        help="Max actions shown to summarizer per trajectory.",
    )
    parser.add_argument(
        "--distill_server_url",
        type=str,
        default="http://localhost:8000/v1",
        help="OpenAI-compatible server URL for distillation LLM.",
    )
    parser.add_argument(
        "--distill_api_key",
        type=str,
        default="EMPTY",
        help="API key for distillation LLM endpoint.",
    )
    parser.add_argument(
        "--distill_model_name",
        type=str,
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        help="Model name for distillation LLM calls.",
    )
    parser.add_argument(
        "--summary_cache_path",
        type=str,
        default=None,
        help="Optional JSON cache path for per-trajectory summaries.",
    )
    parser.add_argument(
        "--faiss_index_path",
        type=str,
        default=None,
        help="Optional existing FAISS index base path for Memory retrieval.",
    )
    parser.add_argument(
        "--query_dataset",
        type=str,
        default=None,
        help="Optional dataset prefix used in retrieval query formatting.",
    )
    parser.add_argument(
        "--query_domain",
        type=str,
        default=None,
        help="Optional domain prefix used in retrieval query formatting.",
    )
    parser.add_argument(
        "--memory_verbose",
        action="store_true",
        help="Print verbose logs from Memory retrieval internals.",
    )
    parser.add_argument(
        "--rough_words_min",
        type=int,
        default=80,
        help="Minimum words for rough high-level strategy estimate (discrete_rough mode).",
    )
    parser.add_argument(
        "--rough_words_max",
        type=int,
        default=100,
        help="Maximum words for rough high-level strategy estimate (discrete_rough mode).",
    )
    return parser.parse_args()


def minimal_resize_by_pixels(image: Image.Image, max_pixels: int) -> Image.Image:
    if max_pixels <= 0:
        raise ValueError(f"max_pixels must be positive, got {max_pixels}")
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size: {(width, height)}")

    current_pixels = width * height
    if current_pixels <= max_pixels:
        return image

    scale = math.sqrt(max_pixels / current_pixels)
    resized_width = max(28, int(width * scale))
    resized_height = max(28, int(height * scale))
    resized_width = max(28, (resized_width // 28) * 28)
    resized_height = max(28, (resized_height // 28) * 28)
    return image.resize((resized_width, resized_height), Image.BICUBIC)


def extract_image_url_from_round(round_obj: dict) -> str:
    if "messages" not in round_obj:
        raise KeyError("Round is missing 'messages'")
    messages = round_obj["messages"]
    if not isinstance(messages, list):
        raise TypeError(f"'messages' must be a list, got {type(messages)}")

    for msg in messages:
        if not isinstance(msg, dict):
            raise TypeError(f"Each message must be a dict, got {type(msg)}")
        content = msg.get("content")
        if isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    raise TypeError(f"Content item must be a dict, got {type(item)}")
                if item.get("type") == "image_url":
                    image_url = item.get("image_url", {}).get("url")
                    if not isinstance(image_url, str) or not image_url:
                        raise ValueError("image_url.url must be a non-empty string")
                    return image_url

    raise ValueError("No image_url found in round messages")


def normalize_response_to_text(response_obj) -> str:
    if isinstance(response_obj, str):
        return response_obj
    if isinstance(response_obj, list):
        if len(response_obj) == 0:
            raise ValueError("response list is empty")
        response_obj = response_obj[0]
    if isinstance(response_obj, dict):
        if "content" not in response_obj:
            raise KeyError("response dict is missing 'content'")
        content = response_obj["content"]
        if not isinstance(content, str):
            raise TypeError(f"response['content'] must be str, got {type(content)}")
        return content
    raise TypeError(f"Unsupported response type: {type(response_obj)}")


def decode_base64_image(image_url: str) -> Image.Image:
    if not isinstance(image_url, str) or not image_url:
        raise ValueError("image_url must be a non-empty string")

    if image_url.startswith("data:image"):
        if "," not in image_url:
            raise ValueError("Invalid data URL image format")
        image_b64 = image_url.split(",", 1)[1]
    else:
        image_b64 = image_url

    image_bytes = base64.b64decode(image_b64)
    return Image.open(BytesIO(image_bytes)).convert("RGB")


def trajectory_to_text_and_images(trajectory_obj: dict, max_pixels: int) -> tuple[str, List[Image.Image]]:
    if "rounds" not in trajectory_obj:
        raise KeyError("Trajectory is missing 'rounds'")
    rounds = trajectory_obj["rounds"]
    if not isinstance(rounds, list) or len(rounds) == 0:
        raise ValueError("'rounds' must be a non-empty list")

    trajectory_text = ""
    trajectory_images: List[Image.Image] = []
    for round_obj in rounds:
        if not isinstance(round_obj, dict):
            raise TypeError(f"Each round must be a dict, got {type(round_obj)}")
        image_url = extract_image_url_from_round(round_obj)
        action_text = normalize_response_to_text(round_obj.get("response"))

        image = decode_base64_image(image_url)
        image = minimal_resize_by_pixels(image, max_pixels=max_pixels)
        trajectory_images.append(image)

        trajectory_text += (
            f"{DEFAULT_IM_START_TOKEN}user\n"
            f"{DEFAULT_IMAGE_TOKEN}{action_text}"
            f"{DEFAULT_IM_END_TOKEN}\n"
        )

    if len(trajectory_images) == 0:
        raise ValueError("No trajectory images found after parsing rounds")
    return trajectory_text, trajectory_images


def collect_trajectory_files(
    root_dir: str,
    suffix: str,
    max_files: int | None,
    path_contains: str | None,
    exclude_path_contains: str | None,
) -> List[Path]:
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"trajectory_dir does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"trajectory_dir is not a directory: {root}")

    files = sorted(root.rglob(f"*{suffix}"))
    if len(files) == 0:
        raise ValueError(f"No files ending with '{suffix}' found under {root}")

    if path_contains is not None:
        path_contains = path_contains.strip().strip("/")
        if not path_contains:
            raise ValueError("path_contains cannot be empty when provided")
        needle = f"/{path_contains}/"
        files = [p for p in files if needle in p.as_posix()]
        if len(files) == 0:
            raise ValueError(
                f"No files matched path filter '{needle}' under {root} with suffix '{suffix}'"
            )

    if exclude_path_contains is not None:
        exclude_path_contains = exclude_path_contains.strip()
        if not exclude_path_contains:
            raise ValueError("exclude_path_contains cannot be empty when provided")
        files = [p for p in files if exclude_path_contains not in p.as_posix()]
        if len(files) == 0:
            raise ValueError(
                f"All files were excluded by exclude_path_contains='{exclude_path_contains}'"
            )

    if max_files is not None:
        if max_files <= 0:
            raise ValueError(f"max_files must be positive when provided, got {max_files}")
        files = files[:max_files]
    return files


def load_json_file(path: str | Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def first_screenshot_from_trajectory(trajectory_obj: Dict) -> str:
    rounds = trajectory_obj.get("rounds")
    if not isinstance(rounds, list) or len(rounds) == 0:
        raise ValueError("Trajectory must contain non-empty rounds")
    first_round = rounds[0]
    if not isinstance(first_round, dict):
        raise TypeError(f"First round must be dict, got {type(first_round)}")
    return extract_image_url_from_round(first_round)


def tokenize_trajectory_obj(trajectory_obj: Dict, processor, max_pixels: int) -> int:
    trajectory_text, trajectory_images = trajectory_to_text_and_images(
        trajectory_obj=trajectory_obj,
        max_pixels=max_pixels,
    )
    processed = processor(
        text=[trajectory_text],
        images=trajectory_images,
        padding=False,
        return_tensors="pt",
    )
    return int(processed["input_ids"].shape[-1])


def tokenize_text(text: str, processor) -> int:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be non-empty for tokenization")
    encoded = processor.tokenizer(
        text,
        add_special_tokens=False,
        padding=False,
        return_tensors="pt",
    )
    return int(encoded["input_ids"].shape[-1])


def make_dummy_guidance_block(word_count: int) -> str:
    if word_count <= 0:
        raise ValueError(f"word_count must be positive, got {word_count}")
    body = " ".join(["strategy"] * word_count)
    return f"[Experience Guidance]\n{body}"


def print_range_report(
    *,
    title: str,
    trajectory_dir: str,
    model_id: str,
    files_processed: int,
    raw_tokens_total: int,
    raw_tokens_min: int,
    raw_tokens_max: int,
    compressed_tokens_total_min: int,
    compressed_tokens_total_max: int,
) -> None:
    if files_processed <= 0:
        raise ValueError("files_processed must be positive")
    if raw_tokens_total <= 0:
        raise ValueError("raw_tokens_total must be positive")
    if compressed_tokens_total_min <= 0:
        raise ValueError("compressed_tokens_total_min must be positive")
    if compressed_tokens_total_max <= 0:
        raise ValueError("compressed_tokens_total_max must be positive")
    if compressed_tokens_total_min > compressed_tokens_total_max:
        raise ValueError("compressed_tokens_total_min cannot exceed compressed_tokens_total_max")

    raw_tokens_avg = raw_tokens_total / files_processed
    # Worst-case: larger compressed tokens. Best-case: smaller compressed tokens.
    compression_rate_min = raw_tokens_total / compressed_tokens_total_max
    compression_rate_max = raw_tokens_total / compressed_tokens_total_min
    reduction_min = 1.0 - (compressed_tokens_total_max / raw_tokens_total)
    reduction_max = 1.0 - (compressed_tokens_total_min / raw_tokens_total)

    print("=" * 72)
    print(title)
    print("=" * 72)
    print(f"trajectory_dir:           {os.path.abspath(trajectory_dir)}")
    print(f"model_id:                 {model_id}")
    print(f"files_processed:          {files_processed}")
    print("-" * 72)
    print(f"raw_tokens_total:         {raw_tokens_total}")
    print(f"raw_tokens_avg:           {raw_tokens_avg:.2f}")
    print(f"raw_tokens_min:           {raw_tokens_min}")
    print(f"raw_tokens_max:           {raw_tokens_max}")
    print(f"compressed_tokens_min:    {compressed_tokens_total_min}")
    print(f"compressed_tokens_max:    {compressed_tokens_total_max}")
    print("-" * 72)
    print(f"global_compression_rate:  {compression_rate_min:.2f}x ~ {compression_rate_max:.2f}x")
    print(f"token_reduction:          {reduction_min * 100:.2f}% ~ {reduction_max * 100:.2f}%")
    print("=" * 72)


def format_actions_for_summary(actions: List[Dict], max_actions: int) -> str:
    if max_actions <= 0:
        raise ValueError(f"max_actions must be positive, got {max_actions}")
    if not isinstance(actions, list):
        raise TypeError(f"actions must be list, got {type(actions)}")

    lines: List[str] = []
    for action in actions[:max_actions]:
        if not isinstance(action, dict):
            raise TypeError(f"action must be dict, got {type(action)}")
        name = action.get("name")
        arguments = action.get("arguments")
        if not isinstance(name, str) or not name:
            raise ValueError("action['name'] must be non-empty string")
        if not isinstance(arguments, dict):
            raise TypeError(f"action['arguments'] must be dict, got {type(arguments)}")
        reasoning = arguments.get("reasoning", "")
        if not isinstance(reasoning, str):
            raise TypeError(f"action reasoning must be string, got {type(reasoning)}")
        lines.append(f"- {name}: {reasoning}")
    if len(lines) == 0:
        raise ValueError("No actions available to summarize")
    return "\n".join(lines)


def load_summary_cache(cache_path: str) -> Dict[str, str]:
    cache_file = Path(cache_path)
    if not cache_file.exists():
        return {}
    payload = load_json_file(cache_file)
    if not isinstance(payload, dict):
        raise TypeError(f"Summary cache must be JSON object, got {type(payload)}")
    summaries = payload.get("summaries")
    if not isinstance(summaries, dict):
        raise TypeError("Summary cache must contain object field 'summaries'")
    for key, value in summaries.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("Summary cache keys and values must be strings")
    return summaries


def save_summary_cache(cache_path: str, summaries: Dict[str, str]) -> None:
    cache_file = Path(cache_path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {"summaries": summaries}
    cache_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def chat_completion_text(
    client: OpenAI,
    model_name: str,
    messages: List[Dict],
    max_tokens: int,
    temperature: float,
) -> str:
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        stream=False,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if not hasattr(response, "choices") or len(response.choices) == 0:
        raise ValueError("Distillation response has no choices")
    message = response.choices[0].message
    content = message.content
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Distillation response content is empty")
    return content.strip()


def summarize_trajectory_with_vlm(
    client: OpenAI,
    model_name: str,
    task: str,
    actions_text: str,
    image_b64: Optional[str],
) -> str:
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be non-empty string")
    if not isinstance(actions_text, str) or not actions_text.strip():
        raise ValueError("actions_text must be non-empty string")

    system = (
        "You extract actionable heuristics from SUCCESSFUL GUI agent trajectories.\n"
        "Return EXACTLY 1 sentence starting with 'takeaway:' in this format:\n"
        "takeaway: <ONE concise actionable heuristic>\n"
        "Constraints:\n"
        "- Focus on WHAT strategy worked (not what the agent did).\n"
        "- Must start with 'takeaway:' (exact substring).\n"
        "- Keep it under 20 words.\n"
        "- No quotes, no bullet points, no step-by-step narration, no coordinates/IDs."
    )
    user_text = f"Task: {task}\nActions:\n{actions_text}"
    if image_b64 is None:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_text},
        ]
    else:
        if not isinstance(image_b64, str) or not image_b64.startswith("data:image"):
            raise ValueError("image_b64 must be a data:image URL string when provided")
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": image_b64}},
                ],
            },
        ]

    summary = chat_completion_text(
        client=client,
        model_name=model_name,
        messages=messages,
        max_tokens=128,
        temperature=0.0,
    )
    if "\n" in summary:
        raise ValueError(f"Summary must be single line, got: {summary!r}")
    if not summary.lower().startswith("takeaway:"):
        raise ValueError(f"Summary must start with 'takeaway:', got: {summary!r}")
    return summary


def digest_discrete_memory_with_vlm(
    client: OpenAI,
    model_name: str,
    current_task: str,
    current_image: Optional[str],
    trajectory_summaries: List[str],
) -> str:
    if not isinstance(current_task, str) or not current_task.strip():
        raise ValueError("current_task must be non-empty string")
    if not isinstance(trajectory_summaries, list) or len(trajectory_summaries) == 0:
        raise ValueError("trajectory_summaries must be non-empty list")
    for summary in trajectory_summaries:
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("All trajectory summaries must be non-empty strings")

    summaries_text = "\n".join(f"- {summary}" for summary in trajectory_summaries)
    system = (
        "You are an expert at analyzing past GUI agent experiences to help with a new task.\n"
        "Given the current task, current screenshot, and retrieved experience summaries,\n"
        "synthesize them into focused, actionable guidance.\n\n"
        "Output format: ONE concise paragraph (2-3 sentences) that answers:\n"
        "1. Which strategies from past experiences are MOST relevant to this specific task?\n"
        "2. What key actions or filters should be prioritized?\n\n"
        "IMPORTANT RULES:\n"
        "- Focus ONLY on navigation/search strategies, NOT on when to stop.\n"
        "- Do NOT mention stopping, completing, or finishing the task.\n"
        "- Do NOT give instructions about providing answers or explanations.\n"
        "- Be specific to the current task. Do NOT just repeat the summaries.\n"
        "- Do NOT use bullet points. Write as a coherent paragraph."
    )
    user_text = f"Current Task: {current_task}\n\nRetrieved Experience Summaries:\n{summaries_text}"
    if current_image is None:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_text},
        ]
    else:
        if not isinstance(current_image, str):
            raise TypeError(f"current_image must be string, got {type(current_image)}")
        image_url = current_image if current_image.startswith("data:image") else f"data:image/png;base64,{current_image}"
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            },
        ]

    guidance = chat_completion_text(
        client=client,
        model_name=model_name,
        messages=messages,
        max_tokens=256,
        temperature=0.0,
    )
    return guidance


def report_compression(
    title: str,
    trajectory_dir: str,
    model_id: str,
    files_processed: int,
    raw_tokens_total: int,
    compressed_tokens_total: int,
    raw_tokens_min: int,
    raw_tokens_max: int,
) -> None:
    if files_processed <= 0:
        raise ValueError("files_processed must be positive")
    if raw_tokens_total <= 0:
        raise ValueError("raw_tokens_total must be positive")
    if compressed_tokens_total <= 0:
        raise ValueError("compressed_tokens_total must be positive")

    raw_tokens_avg = raw_tokens_total / files_processed
    compression_rate = raw_tokens_total / compressed_tokens_total
    reduction = 1.0 - (compressed_tokens_total / raw_tokens_total)

    print("=" * 72)
    print(title)
    print("=" * 72)
    print(f"trajectory_dir:           {os.path.abspath(trajectory_dir)}")
    print(f"model_id:                 {model_id}")
    print(f"files_processed:          {files_processed}")
    print("-" * 72)
    print(f"raw_tokens_total:         {raw_tokens_total}")
    print(f"raw_tokens_avg:           {raw_tokens_avg:.2f}")
    print(f"raw_tokens_min:           {raw_tokens_min}")
    print(f"raw_tokens_max:           {raw_tokens_max}")
    print(f"compressed_tokens_total:  {compressed_tokens_total}")
    print("-" * 72)
    print(f"global_compression_rate:  {compression_rate:.2f}x")
    print(f"token_reduction:          {reduction * 100:.2f}%")
    print("=" * 72)


def run_continuous_mode(args: argparse.Namespace, files: List[Path], processor) -> None:
    if args.compressed_tokens <= 0:
        raise ValueError(f"compressed_tokens must be positive, got {args.compressed_tokens}")

    raw_token_lengths: List[int] = []
    for file_path in files:
        trajectory_obj = load_json_file(file_path)
        token_len = tokenize_trajectory_obj(trajectory_obj=trajectory_obj, processor=processor, max_pixels=args.max_pixels)
        raw_token_lengths.append(token_len)

    total_raw_tokens = int(sum(raw_token_lengths))
    total_compressed_tokens = len(raw_token_lengths) * args.compressed_tokens
    report_compression(
        title="CoMEM Continuous Compression Report",
        trajectory_dir=args.trajectory_dir,
        model_id=args.model_id,
        files_processed=len(raw_token_lengths),
        raw_tokens_total=total_raw_tokens,
        compressed_tokens_total=total_compressed_tokens,
        raw_tokens_min=min(raw_token_lengths),
        raw_tokens_max=max(raw_token_lengths),
    )
    print(f"compressed_tokens_each:   {args.compressed_tokens}")
    print(f"max_pixels:               {args.max_pixels}")


def run_discrete_distill_mode(args: argparse.Namespace, files: List[Path], processor) -> None:
    if args.similar_num <= 0:
        raise ValueError(f"similar_num must be positive, got {args.similar_num}")
    if args.discrete_memory_max_actions <= 0:
        raise ValueError(
            f"discrete_memory_max_actions must be positive, got {args.discrete_memory_max_actions}"
        )

    summary_cache: Dict[str, str] = {}
    if args.summary_cache_path is not None:
        summary_cache = load_summary_cache(args.summary_cache_path)
    summary_cache_updated = False

    if args.memory_verbose:
        memory = Memory(
            training_data_path=args.trajectory_dir,
            agent=None,
            faiss_index_path=args.faiss_index_path,
            multimodal=True,
            bank_size=None,
        )
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            memory = Memory(
                training_data_path=args.trajectory_dir,
                agent=None,
                faiss_index_path=args.faiss_index_path,
                multimodal=True,
                bank_size=None,
            )
    client = OpenAI(base_url=args.distill_server_url, api_key=args.distill_api_key)

    trajectory_token_cache: Dict[str, int] = {}
    raw_retrieved_tokens_per_query: List[int] = []
    distilled_tokens_per_query: List[int] = []
    retrieved_counts: List[int] = []

    for query_path in files:
        query_obj = load_json_file(query_path)
        query_task = query_obj.get("task_description")
        if not isinstance(query_task, str) or not query_task.strip():
            raise ValueError(f"Query trajectory missing valid task_description: {query_path}")
        query_image = first_screenshot_from_trajectory(query_obj)

        if args.memory_verbose:
            _, experience_actions, experience_images, file_id_list = memory.construct_experience_memory(
                current_question=query_task,
                agent=None,
                current_image=query_image,
                dataset=args.query_dataset,
                domain=args.query_domain,
                similar_num=args.similar_num,
            )
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                _, experience_actions, experience_images, file_id_list = memory.construct_experience_memory(
                    current_question=query_task,
                    agent=None,
                    current_image=query_image,
                    dataset=args.query_dataset,
                    domain=args.query_domain,
                    similar_num=args.similar_num,
                )
        if len(file_id_list) != args.similar_num:
            raise ValueError(
                f"Expected exactly {args.similar_num} retrieved trajectories, got {len(file_id_list)} for query {query_path}"
            )
        if not (len(file_id_list) == len(experience_actions) == len(experience_images)):
            raise ValueError("Retrieved file_id_list/experience_actions/experience_images lengths must match")

        selected_files = memory.selected_conversations
        if not isinstance(selected_files, list):
            raise TypeError("memory.selected_conversations must be a list")

        retrieved_paths: List[str] = []
        for file_id in file_id_list:
            matches = [fp for fp in selected_files if isinstance(fp, str) and fp.endswith(f"/{file_id}.jsonl")]
            if len(matches) != 1:
                raise ValueError(f"Could not uniquely map file_id={file_id!r} to a selected file path")
            retrieved_paths.append(matches[0])

        raw_tokens_this_query = 0
        summaries: List[str] = []
        for file_id, actions, imgs, file_path in zip(file_id_list, experience_actions, experience_images, retrieved_paths):
            if file_path not in trajectory_token_cache:
                trajectory_obj = load_json_file(file_path)
                trajectory_token_cache[file_path] = tokenize_trajectory_obj(
                    trajectory_obj=trajectory_obj,
                    processor=processor,
                    max_pixels=args.max_pixels,
                )
            raw_tokens_this_query += trajectory_token_cache[file_path]

            cached_summary = summary_cache.get(file_id)
            if cached_summary is not None:
                if not isinstance(cached_summary, str) or not cached_summary.strip():
                    raise ValueError(f"Cached summary for file_id={file_id!r} is invalid")
                summary = cached_summary
            else:
                memory_file = load_json_file(file_path)
                task = memory_file.get("task_description")
                if not isinstance(task, str) or not task.strip():
                    raise ValueError(f"Retrieved file missing task_description: {file_path}")
                actions_text = format_actions_for_summary(actions=actions, max_actions=args.discrete_memory_max_actions)
                first_img = imgs[0] if (isinstance(imgs, list) and len(imgs) > 0) else None
                summary = summarize_trajectory_with_vlm(
                    client=client,
                    model_name=args.distill_model_name,
                    task=task,
                    actions_text=actions_text,
                    image_b64=first_img,
                )
                summary_cache[file_id] = summary
                summary_cache_updated = True
            summaries.append(summary)

        guidance = digest_discrete_memory_with_vlm(
            client=client,
            model_name=args.distill_model_name,
            current_task=query_task,
            current_image=query_image,
            trajectory_summaries=summaries,
        )
        guidance_block = f"[Experience Guidance]\n{guidance}"
        distilled_tokens = tokenize_text(guidance_block, processor=processor)

        raw_retrieved_tokens_per_query.append(raw_tokens_this_query)
        distilled_tokens_per_query.append(distilled_tokens)
        retrieved_counts.append(len(file_id_list))

    if args.summary_cache_path is not None and summary_cache_updated:
        save_summary_cache(args.summary_cache_path, summary_cache)

    total_raw_tokens = int(sum(raw_retrieved_tokens_per_query))
    total_distilled_tokens = int(sum(distilled_tokens_per_query))
    if total_raw_tokens <= 0:
        raise ValueError("Total raw retrieved tokens must be positive")
    if total_distilled_tokens <= 0:
        raise ValueError("Total distilled tokens must be positive")

    report_compression(
        title="Discrete Distillation Compression Report",
        trajectory_dir=args.trajectory_dir,
        model_id=args.model_id,
        files_processed=len(files),
        raw_tokens_total=total_raw_tokens,
        compressed_tokens_total=total_distilled_tokens,
        raw_tokens_min=min(raw_retrieved_tokens_per_query),
        raw_tokens_max=max(raw_retrieved_tokens_per_query),
    )
    avg_retrieved = sum(retrieved_counts) / len(retrieved_counts)
    avg_distilled = total_distilled_tokens / len(distilled_tokens_per_query)
    print(f"similar_num:               {args.similar_num}")
    print(f"avg_retrieved_count:       {avg_retrieved:.2f}")
    print(f"avg_distilled_tokens:      {avg_distilled:.2f}")
    print(f"distill_model_name:        {args.distill_model_name}")
    print(f"distill_server_url:        {args.distill_server_url}")


def run_discrete_rough_mode(args: argparse.Namespace, files: List[Path], processor) -> None:
    if args.similar_num <= 0:
        raise ValueError(f"similar_num must be positive, got {args.similar_num}")
    if args.rough_words_min <= 0:
        raise ValueError(f"rough_words_min must be positive, got {args.rough_words_min}")
    if args.rough_words_max <= 0:
        raise ValueError(f"rough_words_max must be positive, got {args.rough_words_max}")
    if args.rough_words_min > args.rough_words_max:
        raise ValueError(
            f"rough_words_min cannot exceed rough_words_max: {args.rough_words_min} > {args.rough_words_max}"
        )

    if args.memory_verbose:
        memory = Memory(
            training_data_path=args.trajectory_dir,
            agent=None,
            faiss_index_path=args.faiss_index_path,
            multimodal=True,
            bank_size=None,
        )
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            memory = Memory(
                training_data_path=args.trajectory_dir,
                agent=None,
                faiss_index_path=args.faiss_index_path,
                multimodal=True,
                bank_size=None,
            )

    trajectory_token_cache: Dict[str, int] = {}
    raw_retrieved_tokens_per_query: List[int] = []
    retrieved_counts: List[int] = []

    for query_path in files:
        query_obj = load_json_file(query_path)
        query_task = query_obj.get("task_description")
        if not isinstance(query_task, str) or not query_task.strip():
            raise ValueError(f"Query trajectory missing valid task_description: {query_path}")
        query_image = first_screenshot_from_trajectory(query_obj)

        if args.memory_verbose:
            _, experience_actions, experience_images, file_id_list = memory.construct_experience_memory(
                current_question=query_task,
                agent=None,
                current_image=query_image,
                dataset=args.query_dataset,
                domain=args.query_domain,
                similar_num=args.similar_num,
            )
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                _, experience_actions, experience_images, file_id_list = memory.construct_experience_memory(
                    current_question=query_task,
                    agent=None,
                    current_image=query_image,
                    dataset=args.query_dataset,
                    domain=args.query_domain,
                    similar_num=args.similar_num,
                )

        if len(file_id_list) != args.similar_num:
            raise ValueError(
                f"Expected exactly {args.similar_num} retrieved trajectories, got {len(file_id_list)} for query {query_path}"
            )
        if not (len(file_id_list) == len(experience_actions) == len(experience_images)):
            raise ValueError("Retrieved file_id_list/experience_actions/experience_images lengths must match")

        selected_files = memory.selected_conversations
        if not isinstance(selected_files, list):
            raise TypeError("memory.selected_conversations must be a list")

        retrieved_paths: List[str] = []
        for file_id in file_id_list:
            matches = [fp for fp in selected_files if isinstance(fp, str) and fp.endswith(f"/{file_id}.jsonl")]
            if len(matches) != 1:
                raise ValueError(f"Could not uniquely map file_id={file_id!r} to a selected file path")
            retrieved_paths.append(matches[0])

        raw_tokens_this_query = 0
        for file_path in retrieved_paths:
            if file_path not in trajectory_token_cache:
                trajectory_obj = load_json_file(file_path)
                trajectory_token_cache[file_path] = tokenize_trajectory_obj(
                    trajectory_obj=trajectory_obj,
                    processor=processor,
                    max_pixels=args.max_pixels,
                )
            raw_tokens_this_query += trajectory_token_cache[file_path]

        raw_retrieved_tokens_per_query.append(raw_tokens_this_query)
        retrieved_counts.append(len(file_id_list))

    guidance_tokens_min = tokenize_text(make_dummy_guidance_block(args.rough_words_min), processor=processor)
    guidance_tokens_max = tokenize_text(make_dummy_guidance_block(args.rough_words_max), processor=processor)
    if guidance_tokens_min > guidance_tokens_max:
        raise ValueError(
            f"Tokenized rough range is invalid: min={guidance_tokens_min}, max={guidance_tokens_max}"
        )

    total_raw_tokens = int(sum(raw_retrieved_tokens_per_query))
    total_compressed_min = len(files) * guidance_tokens_min
    total_compressed_max = len(files) * guidance_tokens_max

    print_range_report(
        title="Discrete Rough Compression Report",
        trajectory_dir=args.trajectory_dir,
        model_id=args.model_id,
        files_processed=len(files),
        raw_tokens_total=total_raw_tokens,
        raw_tokens_min=min(raw_retrieved_tokens_per_query),
        raw_tokens_max=max(raw_retrieved_tokens_per_query),
        compressed_tokens_total_min=total_compressed_min,
        compressed_tokens_total_max=total_compressed_max,
    )
    avg_retrieved = sum(retrieved_counts) / len(retrieved_counts)
    print(f"similar_num:               {args.similar_num}")
    print(f"avg_retrieved_count:       {avg_retrieved:.2f}")
    print(f"rough_words_range:         {args.rough_words_min} ~ {args.rough_words_max}")
    print(f"guidance_tokens_range:     {guidance_tokens_min} ~ {guidance_tokens_max}")


def main() -> None:
    args = parse_args()
    files = collect_trajectory_files(
        root_dir=args.trajectory_dir,
        suffix=args.file_suffix,
        max_files=args.max_files,
        path_contains=args.path_contains,
        exclude_path_contains=args.exclude_path_contains,
    )
    processor = AutoProcessor.from_pretrained(args.model_id, use_fast=True)

    if args.mode == "continuous":
        run_continuous_mode(args=args, files=files, processor=processor)
    elif args.mode == "discrete_distill":
        run_discrete_distill_mode(args=args, files=files, processor=processor)
    elif args.mode == "discrete_rough":
        run_discrete_rough_mode(args=args, files=files, processor=processor)
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    main()

