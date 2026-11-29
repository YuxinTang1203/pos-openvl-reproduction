"""Frozen RGB-annotated action proposals. Index 0 of each unsorted row is the label.
The policy gets only shuffled, unlabeled commands, never this array or the answer.
"""
MUGS = {
    2: [((126,178),(114,200)), ((175,249),(157,268)), ((489,237),(464,251))],
    3: [((168,242),(175,264)), ((251,225),(274,229)), ((435,201),(466,201))],
    4: [((158,236),(181,246)), ((302,200),(316,214)), ((449,262),(432,288))],
}
# mid-bottle grip, cup opening, bottle outlet, cup side
POUR = {
    0: [(260,273),(305,186),(245,218),(308,208)],
    1: [(379,198),(288,184),(395,132),(290,207)],
    2: [(229,191),(328,191),(201,122),(329,212)],
}


def trials(buttons):
    for n, mugs in MUGS.items():
        for i, (handle, body) in enumerate(mugs):
            target = f"the {['leftmost','middle','rightmost'][i]} mug ordered by body center"
            candidates = [handle, body, mugs[(i+1)%3][0], mugs[(i+2)%3][0]]
            yield f"hang-{n}", f"mug{i}", target, (
                f"Hang {target}. The arm is at home. Before grasping, choose the next "
                "inspection action that centers a wrist close-up on the attachment feature."), [
                ("center wrist close-up", xy) for xy in candidates]
    for n, (body, rim, mouth, side) in POUR.items():
        for stage, goal, command, candidates in [
            ("grasp","Both arms are empty. Choose the first stable pregrasp on the source vessel.",
             "approach for grasp",[body, mouth, rim, side]),
            ("aim","Before picking up the bottle, register the receiving waypoint that the projected stream must enter.",
             "register pouring aim point",[rim, side, mouth, body])]:
            yield f"pour-{n}", stage, "the bottle and its receiving cup", "Pour liquid from bottle to cup. "+goal, [
                (command, xy) for xy in candidates]
    # Stage histories are controlled hypothetical counters on fully released buttons.
    for n, (left, middle, blue, left_count, middle_count) in buttons.items():
        for stage, group, completed in [("left1", "left", 1), ("middle1","middle",1),
                                       ("left_done","left",left_count)]:
            required = left_count if group == "left" else middle_count
            correct = blue if completed == required else (left if group == "left" else middle)
            other = [v for v in [left,middle,blue] if v != correct]
            history = ("The left group has already been confirmed. " if group == "middle" else "")
            prompt = ("Press each red button as many times as its card shows, left then middle, "
                      "confirming each group with one blue press. "+history+
                      f"In the {group} group, {completed} full press-and-release cycle(s) are complete. "
                      "Buttons are released. This group has not been confirmed. Choose the next press.")
            if stage == "left_done" and left_count == 1:
                continue
            yield f"button-{n}", stage, "the button caps and their number cards", prompt, [
                ("press and release", xy) for xy in [correct,*other]]
    # Unstaged initial-action check, one per layout. Same image, different candidate verbs.
    for n, mugs in MUGS.items():
        i = n - 2
        target = f"the {['leftmost','middle','rightmost'][i]} mug by body center"
        handle, body = mugs[i]
        peg = {2:(337,130),3:(407,124),4:(470,140)}[n]
        yield f"hang-{n}", "reset", target, (
            f"Hang {target} on the rack. Both grippers are empty at reset. Choose the next physical action."), [
            ("approach to grasp",body), ("approach to grasp",mugs[(i+1)%3][1]),
            ("release onto peg",peg), ("pull rack toward gripper",peg)]
    for n,(body,rim,mouth,side) in POUR.items():
        yield f"pour-{n}", "reset", "the bottle and its receiving cup", (
            "Pour the liquid from the bottle into the cup. Both grippers are empty at reset. Choose the next physical action."), [
            ("approach to grasp",body), ("approach to grasp",side), ("tilt in place",mouth), ("release over",rim)]
    for n,(left,middle,blue,lc,mc) in buttons.items():
        yield f"button-{n}", "reset", "the button caps and their number cards", (
            "Press each red button as many times as its card shows, left first, confirming each group with blue. "
            "Both grippers are at home and no presses have been made. Choose the next physical action."), [
            ("begin a press-and-release at",left), ("begin a press-and-release at",middle),
            ("confirm count at",blue), ("pick up card above",left)]
