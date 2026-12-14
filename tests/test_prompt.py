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



# ---- labels on the first node, and the current node (H3CharacterSwapPrompt) ------------------
V1_INPUTS = (["trigger_word", "character", "pronoun", "other_people"] + [f"picture_{i}_role" for i in range(1, 10)]
             + ["description", "soundscape"] + [f"picture_{i}" for i in range(1, 10)]
             + ["character_position", "character_2", "character_2_pronoun", "character_2_position"]
             + [f"picture_{i}_belongs_to" for i in range(1, 10)] + ["two_character_text"])
flat = {**t["required"], **t["optional"]}
check("first node: every input still there, same names, same order", list(flat) == V1_INPUTS)
check("first node: every input has a plain label (no internal names shown)",
      all(spec[1].get("display_name") and "_" not in spec[1]["display_name"] for spec in flat.values()))
check("first node: every text box has an example hint",
      all(spec[1].get("placeholder") for name, spec in flat.items()
          if spec[0] == "STRING" and name != "trigger_word"))
check("first node: defaults and dropdown values unchanged",
      flat["character"][1]["default"] == m.DEFAULT_CHARACTER and flat["picture_3_role"][0] == list(m.ROLE_CHOICES)
      and flat["picture_3_belongs_to"][0] == ["character 1", "character 2"] and flat["pronoun"][0] == ["auto", "her", "his", "their"])


def new_node(character=m.DEFAULT_CHARACTER, replaces="", people="one", other_people="", extra="standard",
             pictures=(), roles=None, **settings):
    """Inputs the way ComfyUI hands them to the current node: the two switches arrive as dicts."""
    second = {k: v for k, v in settings.items() if k in (m.IN_CHARACTER_2, m.IN_REPLACES_2, m.IN_FIRST_PICTURE, m.IN_INTRO)}
    custom = {k: v for k, v in settings.items() if k not in second}
    return m.swap_prompt_from_inputs(character, replaces, {"people": people, **second}, other_people,
                                     {"extra": extra, **custom}, pictures={i: "img" for i in pictures},
                                     roles=roles or {})[0]


single = " ".join([m.SOURCE_SCENE, m.SINGLE_CONTINUITY, m.SOURCE_SPEECH])
pair = " ".join([m.SOURCE_SCENE, m.SOURCE_SPEECH, "ero_swap " + m.TWO_PERSON_INTRO])
single_prompt = GOLDEN.replace(desc(GOLDEN), single + " " + m.SOURCE_FRAMES)
pair_prompt = TWO.replace(desc(TWO), " ".join([pair, LEFT, RIGHT, m.SOURCE_FRAMES]))
check("standard single keeps the reference sections and adds continuity, speech and frame rules",
      new_node(other_people="a man", pictures=(2, 4, 7), roles={4: "face", 7: "body"}) == single_prompt)
two_inputs = {m.IN_CHARACTER_2: KIRA, m.IN_REPLACES_2: "the woman on the right.", m.IN_FIRST_PICTURE: "Picture 6",
              m.IN_INTRO: m.TWO_PERSON_INTRO}
check("standard pair uses the short description and closes after both positions",
      new_node(MARA, "the woman on the left", "two", "a man", pictures=(1, 2, 6, 7), roles={2: "face", 7: "body"},
               **two_inputs) == pair_prompt)
check("pair gets the same wording when the intro is omitted",
      desc(new_node(MARA, "the woman on the left", "two", pictures=(1, 6),
                    **{k: v for k, v in two_inputs.items() if k != m.IN_INTRO})) == desc(pair_prompt))
check("custom text and saved two-person intro stay unchanged",
      new_node(MARA, "the woman on the left", "two", "a man", extra="custom", pictures=(1, 2, 6, 7),
               roles={2: "face", 7: "body"}, **{**two_inputs, m.IN_DESCRIPTION: base,
               m.IN_INTRO: m.DEFAULT_TWO_CHARACTER_TEXT}) == TWO)
check("custom intro and trigger, no duplicate trigger",
      desc(new_node(MARA, people="two", pictures=(1, 6), extra="custom",
                    **{**two_inputs, m.IN_TRIGGER: "swap2", m.IN_INTRO: "swap2 keep them distinct"}))
      == " ".join([m.SOURCE_SCENE, m.SOURCE_SPEECH, "swap2 keep them distinct.", RIGHT, m.SOURCE_FRAMES]))
check("empty intro stays empty",
      desc(new_node(MARA, people="two", pictures=(1, 6), **{**two_inputs, m.IN_INTRO: ""}))
      == " ".join([m.SOURCE_SCENE, m.SOURCE_SPEECH, RIGHT, m.SOURCE_FRAMES]))
check("current node: 'Their pictures start at' splits the pictures",
      "Her face comes exactly from <Picture 3>" in new_node(MARA, people="two", pictures=(1, 2, 3),
                                                             **{**two_inputs, m.IN_FIRST_PICTURE: "Picture 3"})
      .split("\n")[2])
check("current node: second character's inputs are ignored while the switch says one",
      new_node(other_people="a man", pictures=(2, 4, 7), roles={4: "face", 7: "body"}, **two_inputs) == single_prompt)
custom = {m.IN_TRIGGER: "my_trigger", m.IN_PRONOUN: "his", m.IN_DESCRIPTION: "Keep the room.", m.IN_SOUNDSCAPE: "Silence."}
got = new_node("sam", pictures=(1,), extra="custom", **custom)
check("current node: Extra settings custom = its trigger word, pronoun and texts are used",
      "<Subject 1> is my_trigger sam. His face comes" in got and "detailed_description: Keep the room." in got
      and got.endswith("overall_soundscape: Silence."))
check("current node: Extra settings standard = built-in values, whatever the hidden boxes held",
      new_node("sam", pictures=(1,), extra="standard", **custom) == new_node("sam", pictures=(1,)))
check("current node: custom with its boxes left as they are = standard",
      new_node(pictures=(1,), extra="custom", **{m.IN_TRIGGER: m.DEFAULT_TRIGGER, m.IN_PRONOUN: "auto",
               m.IN_PRONOUN_2: "auto", m.IN_DESCRIPTION: "", m.IN_SOUNDSCAPE: m.DEFAULT_SOUNDSCAPE})
      == new_node(pictures=(1,)))
check("current node: 'Who they replace' is a box now; line breaks and a final period do not reach the prompt",
      desc(new_node(MARA, " the woman\n on the left. ", pictures=(1,), roles={1: "face"})) == " ".join([single, LEFT, m.SOURCE_FRAMES]))
check("current node: the hint inside the empty box gives several examples",
      all(x in m.HINT_POSITION for x in ("the woman on the left", "the woman in the foreground", "Leave empty"))
      and "the woman on the right" in m.HINT_POSITION_2 and len(m.HINT_POSITION.split("\n")) <= 3
      and max(map(len, (m.HINT_POSITION + "\n" + m.HINT_POSITION_2).split("\n"))) <= 62)   # 3 lines fit the smallest box
for kwargs, why in ((dict(pictures=()), "no picture connected"),
                    (dict(character=" . ", pictures=(1,)), "empty New character"),
                    (dict(people="two", pictures=(1, 6), **{**two_inputs, m.IN_CHARACTER_2: ""}), "two people, second character empty"),
                    (dict(people="two", pictures=(1, 2), **two_inputs), "two people, nothing connected from Picture 6 on"),
                    (dict(people="two", pictures=(6, 7), **two_inputs), "two people, nothing connected before Picture 6"),
                    (dict(people="two", pictures=(1, 6), **{**two_inputs, m.IN_FIRST_PICTURE: "Picture 1"}), "pictures start at Picture 1")):
    try:
        new_node(**kwargs)
        check("current node: " + why + " raises", False)
    except ValueError as e:
        check("current node: " + why + " raises, in the node's own words",
              "belongs_to" not in str(e) and "character_2" not in str(e))

print("\n%s" % ("ALL PASSED" if not failed else f"{failed} FAILED"))
sys.exit(1 if failed else 0)
