#!/usr/bin/env python3
import argparse
import json
import re
from typing import Optional

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


SYSTEM_PROMPT = """You are a helpful assistant.

# Tools
You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name":"image_zoom_in_tool","description":"Zoom in on a specific region of an image by cropping it based on a bounding box (bbox_2d) and an optional object label.","parameters":{"properties":{"bbox_2d":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4,"description":"The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner."},"label":{"type":"string","description":"The name or label of the object in the specified bounding box (optional)."}},"required":["bbox_2d"], "type":"object"},"args_format": "Format the arguments as a JSON object."}}
</tools>

For the function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""

USER_PROMPT = (
    "\nThink in the mind first, and then decide whether to call tools one or more times "
    "OR provide final answer. Format strictly as: <think>...</think> <tool_call>...</tool_call> "
    "<tool_call>...</tool_call> (if any tools needed) OR <answer>...</answer> (if no tools needed)."
)


def parse_tool_call_bbox(text: str) -> Optional[list[int]]:
    match = re.search(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    if not match:
        return None
    payload = json.loads(match.group(1).strip())
    bbox = payload["arguments"]["bbox_2d"]
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    return [int(v) for v in bbox]


def validate_bbox(bbox: list[int], w: int, h: int) -> bool:
    x0, y0, x1, y1 = bbox
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return False
    if x1 <= x0 or y1 <= y0:
        return False
    return True


def enlarge_bbox(bbox: list[int], image_size: tuple[int, int], factor: float) -> list[int]:
    x0, y0, x1, y1 = bbox
    w, h = image_size
    if factor == 1:
        return bbox
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2
    bw = (x1 - x0) * factor
    bh = (y1 - y0) * factor
    nx0 = max(0, int(cx - bw / 2))
    ny0 = max(0, int(cy - bh / 2))
    nx1 = min(w, int(cx + bw / 2))
    ny1 = min(h, int(cy + bh / 2))
    return [nx0, ny0, nx1, ny1]


def crop_zoom(image: Image.Image, bbox: list[int], enlarge_factor: float, scaleup_factor: float) -> Image.Image:
    bbox = enlarge_bbox(bbox, image.size, enlarge_factor)
    x0, y0, x1, y1 = bbox
    crop = image.crop((x0, y0, x1, y1))
    new_w = max(28, int(crop.width * scaleup_factor))
    new_h = max(28, int(crop.height * scaleup_factor))
    return crop.resize((new_w, new_h), Image.Resampling.LANCZOS).convert("RGB")


def extract_answer(text: str) -> str:
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return text.strip()


def run_inference(
    model,
    processor,
    image_path: str,
    question: str,
    max_iterations: int = 6,
    enlarge_factor: float = 1.5,
    scaleup_factor: float = 2.0,
    max_new_tokens: int = 512,
):
    from qwen_vl_utils import process_vision_info

    base_image = Image.open(image_path).convert("RGB")

    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": base_image},
                {"type": "text", "text": f"Question: {question}{USER_PROMPT}"},
            ],
        },
    ]

    final_text = ""
    for step in range(max_iterations):
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        generated_text = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        print(f"\n[STEP {step}]")
        print(generated_text)

        messages.append({"role": "assistant", "content": [{"type": "text", "text": generated_text}]})

        if "<tool_call>" not in generated_text:
            final_text = generated_text
            break

        bbox = parse_tool_call_bbox(generated_text)
        if bbox is None or not validate_bbox(bbox, base_image.width, base_image.height):
            print("[WARN] Invalid or missing bbox in tool_call. Stopping tool loop.")
            final_text = generated_text
            break

        zoomed_image = crop_zoom(
            base_image,
            bbox=bbox,
            enlarge_factor=enlarge_factor,
            scaleup_factor=scaleup_factor,
        )
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": zoomed_image},
                    {"type": "text", "text": USER_PROMPT},
                ],
            }
        )

    return final_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/content/models/CoF-sft-model-7b")
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--question", type=str, required=True)
    parser.add_argument("--max_iterations", type=int, default=6)
    parser.add_argument("--enlarge_factor", type=float, default=1.5)
    parser.add_argument("--scaleup_factor", type=float, default=2.0)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    args = parser.parse_args()

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    device_map = "auto"

    print("[INFO] Loading processor...")
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)

    print("[INFO] Loading model...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.eval()

    output = run_inference(
        model=model,
        processor=processor,
        image_path=args.image_path,
        question=args.question,
        max_iterations=args.max_iterations,
        enlarge_factor=args.enlarge_factor,
        scaleup_factor=args.scaleup_factor,
        max_new_tokens=args.max_new_tokens,
    )

    print("\n================ FINAL OUTPUT ================")
    print(output)
    print("=============================================")
    print(f"Extracted answer: {extract_answer(output)}")


if __name__ == "__main__":
    main()

