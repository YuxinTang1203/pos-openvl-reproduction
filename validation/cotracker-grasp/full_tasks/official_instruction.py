"""Use the complete original public task, with a common benchmark ending note."""
from dataclasses import replace
import json
from pathlib import Path

ENDING=' After completing every object and relation in the original task, leave the grippers open and return both arms to their initial/home poses with robo.home(arm="both"), as required by RoboDojo. Inspect the completed scene and report the whole-task outcome. Do not stop after a single grasp, short lift, or single completed object.'


def install():
    from pyrualean.hosts import xpolicylab_robodojo_rgb as host
    original=host.dump_card
    def card(toolkit,cell,out_dir):
        result=original(toolkit,cell,out_dir)
        instruction=result.task_language
        if isinstance(instruction,list) and len(instruction)==1:instruction=instruction[0]
        if not isinstance(instruction,str) or not instruction.strip():raise ValueError('Original task instruction missing')
        result=replace(result,task_language=instruction+ENDING)
        out_dir=Path(out_dir)
        (out_dir/'official-instruction.json').write_text(json.dumps(dict(original=instruction,common_ending_note=ENDING,task=cell.task,layout=cell.seed),indent=2))
        (out_dir/'card.json').write_text(result.to_json()+'\n')
        return result
    host.dump_card=card
