"""Local Molmo2-ER inference on public RGB frames."""

import re


def parse(text, sizes):
    # Molmo2 multi-image format: image-number, then zero or more (id,x,y)
    # triplets. A request is for ONE point per image; multiple points abstain.
    found = [[] for _ in sizes]
    for match in re.finditer(r'<(?:points|tracks)\b[^>]*\bcoords="([^"]+)"', text):
        for frame in re.split(r"[\t:;,]", match[1]):
            fields = frame.strip().split()
            if not fields or not all(s.isdigit() for s in fields):
                continue
            image = int(fields[0]) - 1
            if not 0 <= image < len(found) or len(fields[1:]) % 3:
                continue
            w, h = sizes[image]
            for j in range(1, len(fields), 3):
                x, y = map(int, fields[j + 1 : j + 3])
                if x <= 1000 and y <= 1000:
                    found[image].append(
                        [
                            min(h - 1, round(y * h / 1000)),
                            min(w - 1, round(x * w / 1000)),
                        ]
                    )
    return [f[0] if len(f) == 1 else None for f in found]


def predict(processor, model, images, query):
    import torch

    msg = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"Point to {query} in each image."},
                *[{"type": "image", "image": im} for im in images],
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        msg,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    inputs = {
        k: v.to(model.device if model.device.type != "meta" else "cuda:0")
        if torch.is_tensor(v)
        else v
        for k, v in inputs.items()
    }
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=100, do_sample=False)
    text = processor.tokenizer.decode(
        output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )
    return {"raw": text, "rc": parse(text, [im.size for im in images])}


def load_model(weights, offload=False, *, low_vram=False):
    import torch
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
    )

    processor = AutoProcessor.from_pretrained(
        weights, trust_remote_code=True, local_files_only=True
    )
    options = {
        "dtype": torch.bfloat16,
        "trust_remote_code": True,
        "local_files_only": True,
    }
    if low_vram:
        # Keep the local vision-language model in RAM when Isaac and SAM3 share the GPU.
        model = AutoModelForImageTextToText.from_pretrained(weights, **options)
    elif offload:
        from accelerate import cpu_offload

        model = AutoModelForImageTextToText.from_pretrained(weights, **options)
        cpu_offload(model, torch.device("cuda:0"), offload_buffers=True)
    else:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            llm_int8_skip_modules=["model.vision_backbone", "lm_head"],
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            weights,
            device_map={"": "cuda:0"},
            quantization_config=quant,
            **options,
        )
    return processor, model.eval()
