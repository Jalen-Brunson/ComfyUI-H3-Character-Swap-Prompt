"""H3 Character Swap Prompt (simple).

Writes the five-section MiniMax H3 reference prompt for a character swap:

    subject_definitions / summary / retention_analysis /
    detailed_description / overall_soundscape

The node has nine optional picture inputs. Pictures are numbered in the order
of the CONNECTED inputs (1..N, gaps closed), which is the same numbering the
core "MiniMax H3 Reference to Video" node gives its connected ref_image
sockets, so <Picture N> in the text always points at the right image.

No dependencies beyond the Python standard library.
"""
import re

MAX_PICTURES = 9

# dropdown label -> roles, in the order they are written
ROLE_CHOICES = {
    "face + hair": ("face", "hair"),
    "face": ("face",),
    "hair": ("hair",),
    "body": ("body",),
    "face + body": ("face", "body"),
    "hair + body": ("hair", "body"),
    "outfit": ("outfit",),
    "appearance": ("appearance",),
}

DEFAULT_TRIGGER = "ero_swap"
DEFAULT_CHARACTER = ("a woman with long dark hair worn down. "
                     "She is wearing a white t-shirt and jeans.")
DEFAULT_DESCRIPTION = (
    "Preserve <Video 1>'s scene, background, lighting, framing, camera movement, "
    "and action timing. Match its body poses, gestures, head movements, gaze, "
    "facial expressions, fluids, and mouth movements throughout the shot. "
    "Apply only the character changes specified in subject_definitions.")
DEFAULT_SOUNDSCAPE = ("<Audio 1> is the entire soundtrack, preserving its voices "
                      "and their timing; no additional sound is generated.")

_PRONOUNS = {"her": "Her", "his": "His", "their": "Their"}


def _one_line(text):
    """Widget text -> one line, no trailing period (the node adds it)."""
    return re.sub(r"\s+", " ", text or "").strip().rstrip(".").strip()


def _join(items):
    items = list(items)
    if len(items) <= 1:
        return items[0] if items else ""
    return ", ".join(items[:-1]) + " and " + items[-1]


def guess_pronoun(description):
    d = description.lower()
    if re.search(r"\b(woman|girl|lady|female|she)\b", d):
        return "Her"
    if re.search(r"\b(man|guy|male|boy|he)\b", d):
        return "His"
    return "Their"


def with_trigger(trigger_word, character):
    """'mara with brown hair' -> 'ero_swap mara with brown hair'.
    Left alone when the text already contains the trigger word."""
    trigger = _one_line(trigger_word)
    character = _one_line(character)
    if not trigger:
        return character
    if re.search(r"(?<![\w-])" + re.escape(trigger) + r"(?![\w-])", character,
                 flags=re.IGNORECASE):
        return character
    return f"{trigger} {character}".strip()


def build_prompt(trigger_word, character, picture_roles, other_people="",
                 description="", soundscape="", pronoun="auto"):
    """picture_roles: one dropdown label per CONNECTED picture, in input order
    (its position + 1 is the picture's <Picture N> number)."""
    for label in picture_roles:
        if label not in ROLE_CHOICES:
            raise ValueError(f"H3 Character Swap Prompt: unknown picture role {label!r}; "
                             f"expected one of {list(ROLE_CHOICES)}")
    if not _one_line(character):
        raise ValueError("H3 Character Swap Prompt: 'character' is empty. Describe the new "
                         "character, e.g. \"mara with brown hair in a ponytail. She is "
                         "wearing a red dress.\"")
    if not picture_roles:
        raise ValueError("H3 Character Swap Prompt: no picture is connected. Connect at "
                         "least one reference picture of the new character (to this node "
                         "AND to the same-numbered ref_image input of MiniMax H3 Reference "
                         "to Video).")
    subject = with_trigger(trigger_word, character)
    pron = _PRONOUNS.get(pronoun) or guess_pronoun(subject)
    others = [o for o in (_one_line(line) for line in (other_people or "").splitlines()) if o]

    pics = [(f"<Picture {i}>", ROLE_CHOICES[label])
            for i, label in enumerate(picture_roles, 1)]

    def having(role):
        return [tag for tag, roles in pics if role in roles]

    faces, hairs, outfits = having("face"), having("hair"), having("outfit")
    bodies, looks = having("body"), having("appearance")

    # ---- subject_definitions ----
    parts = [f"<Subject 1> is {subject}."]
    if faces:
        line = f"{pron} face comes exactly from {faces[0]}"
        rest = faces[1:]
        if rest:
            angle = ("shows the same face from another angle" if len(rest) == 1
                     else "show the same face from other angles")
            line += f", and {_join(rest)} {angle} as reinforcement"
        parts.append(line + ".")
    if hairs:
        parts.append(f"{pron} hairstyle comes from {_join(hairs)}.")
    if outfits:
        parts.append(f"{pron} outfit comes from {_join(outfits)}.")
    if bodies:
        parts.append(f"{pron} body type and build come from {_join(bodies)}.")
    if looks:
        parts.append(f"{pron} overall appearance comes from {_join(looks)}.")
    sd_lines = [" ".join(parts)]
    sd_lines += [f"<Subject {n}> is {desc}." for n, desc in enumerate(others, 2)]

    # ---- summary ----
    sources = []
    if faces:
        sources.append(f"the face of {faces[0]}")
    if hairs:
        sources.append(f"the hairstyle and hair color of {hairs[0]}")
    if outfits:
        sources.append(f"the clothing of {outfits[0]}")
    if bodies:
        sources.append(f"the body type and build of {bodies[0]}")
    if looks:
        sources.append(f"the overall appearance of {looks[0]}")
    clauses = ["<Subject 1>" + (" with " + _join(sources) if sources else "")]
    clauses += [f"<Subject {n}>" for n in range(2, 2 + len(others))]
    summary = f"[reference generation] Generate {_join(clauses)}."

    # ---- retention_analysis ----
    tgt = "<Subject 1>"
    ra_lines = []
    for tag, roles in pics:
        solo = len(roles) == 1
        labels, descs, marker = [], [], None
        for role in roles:
            if role == "face":
                labels.append(f"face source for {tgt}")
                d = "the facial identity and features are retained exactly"
                if "hair" not in roles and hairs:
                    d += "; the hair in this picture is ignored and replaced"
                descs.append(d)
                marker = marker or "partially_preserved"
            elif role == "hair":
                labels.append(f"hair source for {tgt}")
                descs.append(f"only the hairstyle and color are applied to {tgt}; "
                             "the face in this picture is not used" if solo else
                             f"the hairstyle and color are applied to {tgt}")
                marker = marker or "attribute_transfer"
            elif role == "outfit":
                labels.append(f"outfit source for {tgt}")
                descs.append(f"only the clothing is applied to {tgt}; the face "
                             "and hair in this picture are not used" if solo else
                             f"the clothing is applied to {tgt}")
                marker = marker or "attribute_transfer"
            elif role == "body":
                labels.append(f"body source for {tgt}")
                descs.append(f"only the body type, build, and proportions are "
                             f"applied to {tgt}; the face and hair in this "
                             "picture are not used" if solo else
                             f"the body type, build, and proportions are applied to {tgt}")
                marker = marker or "attribute_transfer"
            elif role == "appearance":
                labels.append(f"appearance source for {tgt}")
                descs.append(f"the overall appearance is applied to {tgt}")
                marker = marker or "partially_preserved"
        ra_lines.append(f"{tag} ({', '.join(labels)}): {marker} - " + "; ".join(descs) + ".")

    desc = re.sub(r"\s+", " ", description or "").strip() or DEFAULT_DESCRIPTION
    sound = re.sub(r"\s+", " ", soundscape or "").strip() or DEFAULT_SOUNDSCAPE
    return ("subject_definitions:\n" + "\n".join(sd_lines) + "\n\n"
            "summary:\n" + summary + "\n\n"
            "retention_analysis:\n" + "\n".join(ra_lines) + "\n\n"
            "detailed_description: " + desc + "\n\n"
            "overall_soundscape: " + sound)


class H3CharacterSwapPromptSimple:
    @classmethod
    def INPUT_TYPES(cls):
        roles = list(ROLE_CHOICES)
        required = {
            "trigger_word": ("STRING", {
                "default": DEFAULT_TRIGGER,
                "tooltip": "The LoRA's trigger word. It is put in front of the character "
                           "text for you (not added twice if you already typed it). "
                           "Empty = no trigger word.",
            }),
            "character": ("STRING", {
                "default": DEFAULT_CHARACTER, "multiline": True, "dynamicPrompts": False,
                "tooltip": "The NEW character in words: a name or 'a woman', hair, clothes, "
                           "build, accessories. Example: \"mara with brown hair half up in "
                           "a claw clip. She's wearing a black dress. She has large hoop "
                           "earrings.\" Say what the pictures cannot show (clothes for this "
                           "scene, hairstyle for this scene).",
            }),
            "pronoun": (["auto", "her", "his", "their"], {
                "default": "auto",
                "tooltip": "Used in 'Her face comes exactly from <Picture 1>'. auto = picked "
                           "from the character text (woman/she -> her, man/he -> his, "
                           "otherwise their).",
            }),
            "other_people": ("STRING", {
                "default": "", "multiline": True, "dynamicPrompts": False,
                "tooltip": "People in the source video who are NOT replaced, one per line, "
                           "e.g. 'a man'. Each becomes <Subject 2>, <Subject 3>, ... and "
                           "stays as in the source. Leave empty for a solo video.",
            }),
        }
        for i in range(1, MAX_PICTURES + 1):
            required[f"picture_{i}_role"] = (roles, {
                "default": roles[0],
                "tooltip": f"What the picture connected to picture_{i} is used for. "
                           "face + hair = face and hairstyle from this picture; face = face "
                           "only (hair comes from another picture or the text); body = body "
                           "type and build only; outfit = clothes only; appearance = the "
                           "whole look except the face. Ignored while picture_"
                           f"{i} is not connected.",
            })
        required["description"] = ("STRING", {
            "default": DEFAULT_DESCRIPTION, "multiline": True, "dynamicPrompts": False,
            "tooltip": "What the result keeps from the source video (<Video 1>). The default "
                       "text asks for the same scene, camera, motion and mouth movements with "
                       "only the character changed. Empty = the default text.",
        })
        required["soundscape"] = ("STRING", {
            "default": DEFAULT_SOUNDSCAPE, "multiline": True, "dynamicPrompts": False,
            "tooltip": "The sound line. The default keeps the source video's soundtrack "
                       "(<Audio 1>). Empty = the default text.",
        })
        optional = {
            f"picture_{i}": ("IMAGE", {
                "tooltip": "Connect the SAME picture here and to MiniMax H3 Reference to "
                           "Video. Only tells this node the picture exists; pictures are "
                           "numbered <Picture 1..N> in the order of the connected inputs. "
                           "Bypass or disconnect a Load Image node to leave it out.",
            }) for i in range(1, MAX_PICTURES + 1)
        }
        return {"required": required, "optional": optional}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "compose"
    CATEGORY = "conditioning/minimax"
    DESCRIPTION = ("Writes the structured MiniMax H3 prompt for a character-swap LoRA: the "
                   "trigger word, the new character, which reference picture supplies the "
                   "face / hair / body, and the keep-everything-else description. Connect "
                   "'prompt' to MiniMax H3 Reference to Video.")

    def compose(self, trigger_word, character, pronoun="auto", other_people="",
                description="", soundscape="", **kw):
        connected = [i for i in range(1, MAX_PICTURES + 1)
                     if kw.get(f"picture_{i}") is not None]
        roles = [kw.get(f"picture_{i}_role", "face + hair") for i in connected]
        prompt = build_prompt(trigger_word, character, roles, other_people,
                              description, soundscape, pronoun)
        numbering = ", ".join(f"picture_{i} = <Picture {n}> ({role})"
                              for n, (i, role) in enumerate(zip(connected, roles), 1))
        print(f"[H3CharacterSwapPromptSimple] {len(connected)} picture(s): {numbering}")
        return (prompt,)


NODE_CLASS_MAPPINGS = {"H3CharacterSwapPromptSimple": H3CharacterSwapPromptSimple}
NODE_DISPLAY_NAME_MAPPINGS = {"H3CharacterSwapPromptSimple": "H3 Character Swap Prompt (simple)"}
