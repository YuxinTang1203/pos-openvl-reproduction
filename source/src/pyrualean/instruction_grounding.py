"""Instruction-conditioned visual grounding without a task or part registry."""
from io import BytesIO
from math import isfinite

from PIL import Image

from .task_relations import ask_image_json


def png(image):
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def plan(image, instruction, ask=ask_image_json, focus=None):
    prompt = (
        "Instruction: "+instruction+"\n"+(focus or "Choose the object and functional part you need to locate "
        "for the next physical interaction, given the instruction and the observed scene.")+" "
        "Infer both names from the instruction and image. Return JSON containing object (short "
        "visual noun phrase suitable for text segmentation), part (short specific visual description "
        "including any required ordering), and aim_xy (approximate object center normalized to "
        "0..1000 from top left, or null).")
    result = ask(png(image), prompt)
    for k in ("object","part"):
        if not isinstance(result.get(k),str) or not result[k].strip():
            raise ValueError("Incomplete object/part description")
    return {k:result.get(k) for k in ("object","part","aim_xy")}


def point(value):
    return isinstance(value,list) and len(value)==2 and all(
        type(n) in (float,int) and isfinite(n) and 0<=n<=1000 for n in value)


def continuation(image, instruction, held_query, ask=None):
    """Infer one next-operation relation, not a grasp verdict or motion plan."""
    prompt = (f'Local goal: {instruction}\nThe robot has visually confirmed holding: {held_query}. '
              'Inspect the current RGB and identify whether the NEXT goal requires leaving a facing '
              'surface of the held object free of fingers, due to close separation from another object. '
              'Return JSON with relation (separation, none, or unresolved), reference (short visual noun '
              'phrase for the other object, or null), and reason. '
              'Do not return directions, metric positions, dimensions, candidate numbers or actions: '
              'calibrated geometry and the planned motion determine the facing surface. Ordinary unconstrained transfer is none. '
              'Do not infer a new goal or a different instance. If the required relation/reference is '
              'ambiguous, return unresolved. A separation relation is a planned constraint, not measured geometry.')
    raw = (ask(png(image), prompt) if ask is not None else
           ask_image_json(png(image),prompt,max_attempts=1,timeout_s=30))
    if raw.get('relation') not in ('none','unresolved','separation'):
        raise ValueError('Invalid continuation relation')
    if raw['relation']=='separation':
        if not isinstance(raw.get('reference'),str) or not raw['reference'].strip():
            raise ValueError('Incomplete continuation reference')
    return {k:raw.get(k) for k in ('relation','reference','reason')}


def inspect(image, instruction, query, coarse, camera, ask=ask_image_json):
    box = coarse.get("box_px")
    if box:
        x,y,r,b=box
        pad=max(8,round(max(r-x,b-y)*.15))
        box=(max(0,x-pad),max(0,y-pad),min(image.width,r+pad),min(image.height,b+pad))
    else:
        box=(0,0,image.width,image.height)
    crop=image.crop(box)
    crop.thumbnail((640,640))
    if max(crop.size)<480:
        scale=480/max(crop.size)
        crop=crop.resize((round(crop.width*scale),round(crop.height*scale)),Image.Resampling.BICUBIC)
    prompt=(f"Instruction: {instruction}\nInspect the current RGB crop for the {query['object']}. "
            f"Identify {query['part']} on that instance. Return JSON with status equal to visible "
            "only if the relevant object and location can be distinguished in this image. Otherwise "
            "use status unclear and xy null. For visible, give xy at the functional center in crop "
            "coordinates normalized to 0..1000 from top left. Do not guess through occlusion.")
    raw=ask(png(crop),prompt)
    xy=None
    if raw.get("status")=="visible" and point(raw.get("xy")):
        u,v=raw["xy"]
        xy=[box[0]+u*(box[2]-box[0])/1000,box[1]+v*(box[3]-box[1])/1000]
    return {"camera":camera,"xy":xy,"crop_box":box,"raw":raw,"needs_view":xy is None}


def second_camera(query, coarse, width):
    rc = coarse.get("centroid_rc")
    if rc is not None:
        x = rc[1]/width
    else:
        x = query["aim_xy"][0]/1000 if point(query.get("aim_xy")) else .5
    return "cam_left_wrist" if x < .5 else "cam_right_wrist"


def install(kit,harness):
    import numpy as np
    from .hosts import robodojo_tools as tools
    primitives=kit.robo._backend.toolkit._primitives

    def ground_instruction(instruction, *, camera="cam_head", previous_query=None):
        """Infer an interaction site from a public instruction and the current RGB."""
        if camera not in ("cam_head","cam_left_wrist","cam_right_wrist"):
            raise ValueError("Unknown camera")
        step=primitives.env.get_status()["step"]
        rgb=primitives.env.get_obs()["vision"][camera]["color"]
        image=Image.fromarray(np.asarray(rgb)[...,:3]).convert("RGB")
        query=previous_query or plan(image,instruction)
        location=tools.locate(primitives,query["object"],camera=camera,include_evidence=True)
        result=inspect(image,instruction,query,location,camera)
        if result["needs_view"]:
            wrist = second_camera(query, location, image.width) if camera=="cam_head" else "cam_head"
            alternate_rgb=primitives.env.get_obs()["vision"][wrist]["color"]
            alternate=Image.fromarray(np.asarray(alternate_rgb)[...,:3]).convert("RGB")
            location=tools.locate(primitives,query["object"],camera=wrist,include_evidence=True)
            first=result
            result=inspect(alternate,instruction,query,location,wrist)
            result["initial_view"]=first
        if primitives.env.get_status()["step"]!=step:
            return {"error":"stale_observation"}
        return {**result,"query":query,"coarse_xyz":location.get("center_xyz"),"step":step}

    kit._globals["ground_instruction"]=ground_instruction
    kit.robo.ground_instruction=ground_instruction
    earlier=harness.prompt
    harness.prompt=lambda:earlier()+(
        "\nUse ground_instruction(instruction) to find the interaction site. An unclear head result automatically triggers a wrist view. If needs_view is still true, "
        "move a wrist camera for a closer look and call the same tool with that camera and the "
        "returned previous_query. xy is in pixels of the reported camera.")
