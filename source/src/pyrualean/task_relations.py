"""Extract task landmarks and their image-plane displacement from a single RGB view."""
from math import isfinite

LANDMARKS = {
    "hang": ({"body": "center of selected mug body", "handle": "selected mug handle",
              "peg": "tip of a visible free rack peg"}, [("body", "handle"), ("handle", "peg")]),
    "pour": ({"body": "graspable midsection of bottle", "mouth": "bottle outlet",
              "rim": "center of receiving cup opening"}, [("mouth", "rim"), ("body", "mouth")]),
    "button": ({"left_card": "left number card", "middle_card": "middle number card",
                "left_cap": "center of left red button top", "middle_cap": "center of middle red button top",
                "confirm": "center of blue button top"}, [("left_card", "left_cap"), ("middle_card", "middle_cap")]),
}


def observe_task_relations(task, target, ask_rgb):
    """ask_rgb(prompt) returns a JSON mapping for the current head RGB."""
    parts, pairs = LANDMARKS[task]
    prompt = (f"Inspect the unmarked RGB image. Target: {target}. Identify visible landmarks: {parts}. "
              "Return JSON with points mapping each key to [x,y] in 0..1000, origin top left. "
              "Use null for obscured or ambiguous landmarks. Do not recommend any action.")
    if task == "button":
        prompt += " Also return digits mapping left_card and middle_card to the upright visible digits or null."
    raw = ask_rgb(prompt)
    entries = raw.get("points", raw)
    if isinstance(entries, list):
        entries = {str(e.get("name", e.get("key"))): e.get("xy", e.get("point"))
                   for e in entries if isinstance(e, dict)}
    if not isinstance(entries, dict):
        entries = {}
    points = {}
    for name in parts:
        value = entries.get(name)
        if (isinstance(value, list) and len(value) == 2 and
                all(type(n) in (int, float) and isfinite(n) and 0 <= n <= 1000 for n in value)):
            points[name] = value
    result = {"frame": "head RGB, xy in 0..1000", "points": points,
              "unresolved": [p for p in parts if p not in points], "displacements": []}
    for start, end in pairs:
        if start in points and end in points:
            delta = [b - a for a, b in zip(points[start], points[end])]
            result["displacements"].append({"from": start, "to": end, "delta_xy": delta})
    if task == "button":
        digits = raw.get("digits", {})
        digits = digits if isinstance(digits, dict) else {}
        result["digits"] = {k: digits.get(k) for k in ("left_card", "middle_card")
                            if k in points and str(digits.get(k)) in list("0123456789")}
    return result


def ask_image_json(image, prompt, *, max_attempts=3, timeout_s=90):
    import json
    import os
    from .openai_runtime import image_part
    from .openai_stream import streaming_transport

    body = {"model": os.environ["PYRUALEAN_MODEL"], "temperature": 0, "max_tokens": 3000, "enable_thinking": False,
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [image_part(image), {"type": "text", "text": "Return one JSON object. " + prompt}]}]}
    post = streaming_transport(os.environ["OPENAI_API_KEY"], lambda *args, **kw: None)
    endpoint = os.environ["PYRUALEAN_BASE_URL"].rstrip("/") + "/chat/completions"
    if not 1 <= max_attempts <= 3 or not 0 < timeout_s <= 90:
        raise ValueError('Invalid image-query budget')
    for attempt in range(max_attempts):
        try:
            status, result = post(endpoint, body, timeout_s)
        except TimeoutError:
            if attempt == max_attempts-1:
                raise
            continue
        if status != 200:
            if status in (0, 408, 429, 500, 502, 503, 504) and attempt < max_attempts-1:
                continue
            detail = result.get("error", {}).get("code", "") if isinstance(result, dict) else ""
            raise RuntimeError(f"Vision endpoint HTTP {status} {detail}")
        content = result["choices"][0]["message"]["content"].strip()
        if content.startswith("```"):
            content = "\n".join(content.splitlines()[1:-1])
        try:
            value = json.loads(content)
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
    raise ValueError(f"Invalid vision JSON (finish={result['choices'][0].get('finish_reason')}, prefix={content[:160]!r})")


def install(kit, harness):
    from .hosts.robodojo_native import _png
    from .phase_tools import supported

    if not supported(kit.robo):
        raise ValueError("Task relations require the native RGB robot")
    env = kit.robo._backend.toolkit._primitives.env

    def inspect_task_parts(task, target):
        """Report visible task parts and relative offsets in the head image."""
        if task not in LANDMARKS or not isinstance(target, str) or not target.strip():
            raise ValueError("Supply hang, pour or button and a target description")
        step = env.get_status()["step"]
        image = _png(env.get_obs()["vision"]["cam_head"]["color"])
        result = observe_task_relations(task, target, lambda p: ask_image_json(image, p))
        if env.get_status()["step"] != step:
            return {"source_step": step, "error": "stale_observation"}
        harness._log("inspect_task_parts", task=task, target=target, source_step=step, **result)
        return {"source_step": step, **result}

    kit._globals["inspect_task_parts"] = inspect_task_parts
    kit.robo.inspect_task_parts = inspect_task_parts
    previous = harness.prompt
    harness.prompt = lambda: previous() + (
        "\nAfter locate, inspect_task_parts(task, target) can report visible landmarks "
        "and relative offsets in the head image. Task is 'hang', 'pour' or 'button'. "
        "Units are normalized image coordinates. World motion requires separate 3D geometry.")
