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


# ---- position boxes and a second character ---------------------------------------------
TWO = """subject_definitions:
<Subject 1> is ero_swap mara with brown hair in a ponytail. She is wearing a red dress. Her face comes exactly from <Picture 1>, and <Picture 2> shows the same face from another angle as reinforcement. Her hairstyle comes from <Picture 1>.
<Subject 2> is ero_swap kira with short blonde hair. She is wearing a green coat. Her face comes exactly from <Picture 3>. Her hairstyle comes from <Picture 3>. Her body type and build come from <Picture 4>.
<Subject 3> is a man.

summary:
[reference generation] Generate <Subject 1> with the face of <Picture 1> and the hairstyle and hair color of <Picture 1>, <Subject 2> with the face of <Picture 3>, the hairstyle and hair color of <Picture 3> and the body type and build of <Picture 4> and <Subject 3>.

retention_analysis:
<Picture 1> (face source for <Subject 1>, hair source for <Subject 1>): partially_preserved - the facial identity and features are retained exactly; the hairstyle and color are applied to <Subject 1>.
<Picture 2> (face source for <Subject 1>): partially_preserved - the facial identity and features are retained exactly; the hair in this picture is ignored and replaced.
<Picture 3> (face source for <Subject 2>, hair source for <Subject 2>): partially_preserved - the facial identity and features are retained exactly; the hairstyle and color are applied to <Subject 2>.
<Picture 4> (body source for <Subject 2>): attribute_transfer - only the body type, build, and proportions are applied to <Subject 2>; the face and hair in this picture are not used.

detailed_description: Preserve <Video 1>'s scene, background, lighting, framing, camera movement, and action timing. Match its body poses, gestures, head movements, gaze, facial expressions, fluids, and mouth movements throughout the shot. Apply only the character changes specified in subject_definitions. ero_swap, two women. Keep both women's faces, hair and the action clear and separate. Replace the woman on the left with <Subject 1>. Replace the woman on the right with <Subject 2>.

overall_soundscape: <Audio 1> is the entire soundtrack, preserving its voices and their timing; no additional sound is generated."""
MARA = "mara with brown hair in a ponytail. She is wearing a red dress."
KIRA = "kira with short blonde hair. She is wearing a green coat."
LEFT, RIGHT = "Replace the woman on the left with <Subject 1>.", "Replace the woman on the right with <Subject 2>."
roles = {f"picture_{i}_role": "face + hair" for i in range(1, 10)}
roles.update(picture_2_role="face", picture_7_role="body")
owners = {f"picture_{i}_belongs_to": "character 1" for i in range(1, 10)}
owners.update(picture_6_belongs_to="character 2", picture_7_belongs_to="character 2",
              picture_9_belongs_to="character 2")          # 9 is not connected: ignored
got = node.compose("ero_swap", MARA, "auto", "a man", "", "", "the woman on the left", KIRA, "auto",
                   "the woman on the right.", m.DEFAULT_TWO_CHARACTER_TEXT,
                   picture_1="img", picture_2="img", picture_6="img", picture_7="img", **roles, **owners)[0]
check("two characters: golden prompt (lead-in + both Replace sentences, others start at <Subject 3>)", got == TWO)


def desc(prompt):
    return prompt.split("detailed_description: ")[1].split("\n\noverall_soundscape")[0]


base = m.DEFAULT_DESCRIPTION
solo_pos = m.build_prompt("ero_swap", MARA, ["face"], "a woman", position=" the woman  on the left. ")
check("one character + position: her sentence only, no lead-in", desc(solo_pos) == base + " " + LEFT)
check("no position, one character: description unchanged", desc(m.build_prompt("ero_swap", MARA, ["face"])) == base)
two_args = dict(character_2=KIRA, picture_owners=[1, 2], position="the woman on the left",
                position_2="the woman on the right")
edited = m.build_prompt("ero_swap", MARA, ["face", "face"], two_character_text="two women,\nboth in the foreground", **two_args)
check("lead-in box: edited wording, trigger word and final period added",
      desc(edited) == " ".join([base, "ero_swap, two women, both in the foreground.", LEFT, RIGHT]))
check("lead-in box: empty = no lead-in",
      desc(m.build_prompt("ero_swap", MARA, ["face", "face"], two_character_text="  ", **two_args)) == " ".join([base, LEFT, RIGHT]))
check("lead-in box: trigger word not doubled, none without a trigger word",
      "ero_swap, ero_swap" not in m.build_prompt("ero_swap", MARA, ["face", "face"], two_character_text="ero_swap, two men.", **two_args)
      and desc(m.build_prompt("", MARA, ["face", "face"], **two_args)).startswith(base + " two women. Keep both"))
typed = "Keep the scene. Ero_swap, two women. Keep both women's faces, hair and the action clear and separate. " + LEFT
check("sentences already typed in the description are not written twice",
      desc(m.build_prompt("ero_swap", MARA, ["face", "face"], description=typed, **two_args)) == typed + " " + RIGHT)
inter = m.build_prompt("ero_swap", MARA, ["face", "face + hair", "hair"], character_2=KIRA, picture_owners=[2, 1, 2])
check("pictures can belong to either character in any order",
      "<Subject 1> is ero_swap mara with brown hair in a ponytail. She is wearing a red dress. Her face comes exactly from <Picture 2>. Her hairstyle comes from <Picture 2>." in inter
      and "Her face comes exactly from <Picture 1>. Her hairstyle comes from <Picture 3>." in inter
      and "<Picture 1> (face source for <Subject 2>): partially_preserved - the facial identity and features are retained exactly; the hair in this picture is ignored and replaced." in inter)
for kwargs, why in ((dict(picture_owners=[1, 2]), "picture set to character 2 without a character_2"),
                    (dict(character_2=KIRA, picture_owners=[1, 1]), "character_2 without a picture"),
                    (dict(character_2=KIRA, picture_owners=[2, 2]), "character 1 without a picture"),
                    (dict(picture_owners=[1]), "picture_owners of the wrong length")):
    try:
        m.build_prompt("ero_swap", MARA, ["face", "face"], **kwargs)
        check(why + " raises", False)
    except ValueError:
        check(why + " raises", True)
t = node.INPUT_TYPES()
check("first-release widgets keep their order; new ones are appended and optional",
      list(t["required"])[-2:] == ["description", "soundscape"]
      and list(t["optional"])[:9] == [f"picture_{i}" for i in range(1, 10)]
      and list(t["optional"])[9:13] == ["character_position", "character_2", "character_2_pronoun", "character_2_position"]
      and list(t["optional"])[-1] == "two_character_text")
old_call = node.compose("ero_swap", m.DEFAULT_CHARACTER, "auto", "a man", m.DEFAULT_DESCRIPTION, m.DEFAULT_SOUNDSCAPE,
                        picture_2="img", picture_4="img", picture_7="img",
                        **{f"picture_{i}_role": "face + hair" for i in range(1, 10)} | {"picture_4_role": "face", "picture_7_role": "body"})[0]
check("a first-release call (none of the new inputs) still gives the first-release prompt", old_call == GOLDEN)

print("\n%s" % ("ALL PASSED" if not failed else f"{failed} FAILED"))
sys.exit(1 if failed else 0)
