"""python3 tests/test_prompt.py   (no ComfyUI, no GPU)"""
import importlib.util, os, sys

spec = importlib.util.spec_from_file_location("swap_prompt_nodes", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "nodes.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

GOLDEN = """subject_definitions:
<Subject 1> is ero_swap a woman with long dark hair worn down. She is wearing a white t-shirt and jeans. Her face comes exactly from <Picture 1>, and <Picture 2> shows the same face from another angle as reinforcement. Her hairstyle comes from <Picture 1>. Her body type and build come from <Picture 3>.
<Subject 2> is a man.

summary:
[reference generation] Generate <Subject 1> with the face of <Picture 1>, the hairstyle and hair color of <Picture 1> and the body type and build of <Picture 3> and <Subject 2>.

retention_analysis:
<Picture 1> (face source for <Subject 1>, hair source for <Subject 1>): partially_preserved - the facial identity and features are retained exactly; the hairstyle and color are applied to <Subject 1>.
<Picture 2> (face source for <Subject 1>): partially_preserved - the facial identity and features are retained exactly; the hair in this picture is ignored and replaced.
<Picture 3> (body source for <Subject 1>): attribute_transfer - only the body type, build, and proportions are applied to <Subject 1>; the face and hair in this picture are not used.

detailed_description: Preserve <Video 1>'s scene, background, lighting, framing, camera movement, and action timing. Match its body poses, gestures, head movements, gaze, facial expressions, fluids, and mouth movements throughout the shot. Apply only the character changes specified in subject_definitions.

overall_soundscape: <Audio 1> is the entire soundtrack, preserving its voices and their timing; no additional sound is generated."""

failed = 0


def check(name, ok):
    global failed
    print(("PASS " if ok else "FAIL ") + name)
    failed += not ok


node = m.H3CharacterSwapPromptSimple()
roles = {f"picture_{i}_role": "face + hair" for i in range(1, 10)}
roles.update(picture_4_role="face", picture_7_role="body")
got = node.compose("ero_swap", m.DEFAULT_CHARACTER, "auto", "a man", m.DEFAULT_DESCRIPTION, m.DEFAULT_SOUNDSCAPE,
                   picture_2="img", picture_4="img", picture_7="img", **roles)[0]
check("golden prompt (inputs 2, 4, 7 connected -> <Picture 1..3>)", got == GOLDEN)
check("empty description / soundscape fall back to the defaults",
      m.build_prompt("ero_swap", m.DEFAULT_CHARACTER, ["face + hair", "face", "body"], "a man") == GOLDEN)
check("trigger word is added once", m.with_trigger("ero_swap", "ero_swap mara.") == "ero_swap mara"
      and m.with_trigger("ero_swap", "mara") == "ero_swap mara" and m.with_trigger(" ", "mara") == "mara")
check("pronoun auto", m.guess_pronoun("a man in a suit") == "His" and m.guess_pronoun("mara. She smiles") == "Her"
      and m.guess_pronoun("a robot") == "Their")
check("pronoun override", "His face comes" in m.build_prompt("", "sam", ["face"], pronoun="his"))
solo = m.build_prompt("ero_swap", "a woman", ["face"])
check("one face picture, nobody else", "reinforcement" not in solo and "<Subject 2>" not in solo
      and "Generate <Subject 1> with the face of <Picture 1>." in solo and "ignored and replaced" not in solo)
mix = m.build_prompt("ero_swap", "a woman", ["hair + body", "outfit", "appearance"])
check("hair + body / outfit / appearance wording",
      "<Picture 1> (hair source for <Subject 1>, body source for <Subject 1>): attribute_transfer - the hairstyle and color "
      "are applied to <Subject 1>; the body type, build, and proportions are applied to <Subject 1>." in mix
      and "only the clothing is applied to <Subject 1>" in mix and "Her overall appearance comes from <Picture 3>." in mix)
for args, why in ((("ero_swap", "a woman", []), "no picture connected"), (("ero_swap", " . ", ["face"]), "empty character"),
                  (("ero_swap", "a woman", ["nose"]), "unknown role")):
    try:
        m.build_prompt(*args)
        check(why + " raises", False)
    except ValueError:
        check(why + " raises", True)

print("\n%s" % ("ALL PASSED" if not failed else f"{failed} FAILED"))
sys.exit(1 if failed else 0)
