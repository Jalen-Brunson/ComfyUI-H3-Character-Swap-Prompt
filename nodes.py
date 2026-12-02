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

DEFAULT_TWO_CHARACTER_TEXT = ("two women. Keep both women's faces, hair and the action "
                              "clear and separate.")
OWNER_CHOICES = {"character 1": 1, "character 2": 2}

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


def with_trigger_lead_in(trigger_word, text):
    """'two women. Keep ...' -> 'ero_swap, two women. Keep ...' (one line, ends
    with a period). Left alone when the text already contains the trigger word."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return ""
    trigger = _one_line(trigger_word)
    if trigger and not re.search(r"(?<![\w-])" + re.escape(trigger) + r"(?![\w-])", text,
                                 flags=re.IGNORECASE):
        text = f"{trigger}, {text}"
    return text if text[-1] in ".!?" else text + "."


def add_swap_sentences(description, lead_in, replaces):
    """Append the lead-in and the 'Replace ... with <Subject N>.' sentences,
    skipping what the description already says."""
    have = re.sub(r"\s+", " ", description).lower()
    extra = []
    if lead_in:
        sentences = [x for x in re.split(r"(?<=[.!?])\s+", lead_in) if x]
        if not any(x.lower() in have for x in sentences):
            extra.append(lead_in)
    extra += [x for x in replaces if x.lower() not in have]
    return " ".join([description] + extra) if extra else description


def build_prompt(trigger_word, character, picture_roles, other_people="",
                 description="", soundscape="", pronoun="auto",
                 position="", character_2="", pronoun_2="auto", position_2="",
                 picture_owners=None, two_character_text=None):
    """picture_roles: one dropdown label per CONNECTED picture, in input order
    (its position + 1 is the picture's <Picture N> number).
    picture_owners: 1 or 2 per connected picture (default: all character 1).
    two_character_text: None = the default lead-in, '' = no lead-in."""
    picture_roles = list(picture_roles)
    owners = list(picture_owners) if picture_owners is not None else [1] * len(picture_roles)
    if len(owners) != len(picture_roles) or any(o not in (1, 2) for o in owners):
        raise ValueError("H3 Character Swap Prompt: picture_owners needs one entry (1 or 2) "
                         "per connected picture")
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
    two = bool(_one_line(character_2))
    if not two and 2 in owners:
        raise ValueError("H3 Character Swap Prompt: a connected picture is set to "
                         "'character 2', but character_2 is empty. Describe the second "
                         "character, or set that picture back to 'character 1'.")
    if two and 2 not in owners:
        raise ValueError("H3 Character Swap Prompt: character_2 has no picture. Set "
                         "picture_N_belongs_to to 'character 2' for her pictures. A person "
                         "who is NOT replaced goes in other_people instead.")
    if 1 not in owners:
        raise ValueError("H3 Character Swap Prompt: every connected picture is set to "
                         "'character 2'. The first character needs at least one picture.")

    # (subject number, text, pronoun, position)
    characters = [(1, with_trigger(trigger_word, character), pronoun, position)]
    if two:
        characters.append((2, with_trigger(trigger_word, character_2), pronoun_2, position_2))
    others = [o for o in (_one_line(line) for line in (other_people or "").splitlines()) if o]
    first_other = len(characters) + 1

    pics = [(f"<Picture {i}>", ROLE_CHOICES[label], owner)
            for i, (label, owner) in enumerate(zip(picture_roles, owners), 1)]

    def having(n, role):
        return [tag for tag, roles, owner in pics if owner == n and role in roles]

    sd_lines, clauses = [], []
    for n, subject, pronoun_choice, _ in characters:
        pron = _PRONOUNS.get(pronoun_choice) or guess_pronoun(subject)
        faces, hairs, outfits = having(n, "face"), having(n, "hair"), having(n, "outfit")
        bodies, looks = having(n, "body"), having(n, "appearance")

        # ---- subject_definitions ----
        parts = [f"<Subject {n}> is {subject}."]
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
        sd_lines.append(" ".join(parts))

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
        clauses.append(f"<Subject {n}>" + (" with " + _join(sources) if sources else ""))

    sd_lines += [f"<Subject {n}> is {desc}." for n, desc in enumerate(others, first_other)]
    clauses += [f"<Subject {n}>" for n in range(first_other, first_other + len(others))]
    summary = f"[reference generation] Generate {_join(clauses)}."

    # ---- retention_analysis ----
    ra_lines = []
    for tag, roles, owner in pics:
        tgt = f"<Subject {owner}>"
        solo = len(roles) == 1
        labels, descs, marker = [], [], None
        for role in roles:
            if role == "face":
                labels.append(f"face source for {tgt}")
                d = "the facial identity and features are retained exactly"
                if "hair" not in roles and having(owner, "hair"):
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

    # ---- detailed_description: + lead-in (two characters) + Replace sentences ----
    desc = re.sub(r"\s+", " ", description or "").strip() or DEFAULT_DESCRIPTION
    replaces = []
    for n, _, _, where in characters:
        where = _one_line(where)
        if where:
            replaces.append(f"Replace {where} with <Subject {n}>.")
    lead_in = ""
    if two:
        lead_in = with_trigger_lead_in(
            trigger_word,
            DEFAULT_TWO_CHARACTER_TEXT if two_character_text is None else two_character_text)
    desc = add_swap_sentences(desc, lead_in, replaces)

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
        # Everything below was added after the first release. It is appended LAST (saved
        # workflows store widget values by position) and optional (old API prompts stay valid).
        optional["character_position"] = ("STRING", {
            "default": "",
            "tooltip": "Where the person to replace is in the source video, e.g. 'the woman "
                       "on the left'. Adds 'Replace the woman on the left with <Subject 1>.' "
                       "to the description. Empty = no sentence (fine for a solo video).",
        })
        optional["character_2"] = ("STRING", {
            "default": "", "multiline": True, "dynamicPrompts": False,
            "tooltip": "A SECOND new character, to replace two people at once. Describe her "
                       "like the first one; the trigger word is added for you. Then set "
                       "picture_N_belongs_to to 'character 2' for her pictures. Empty = one "
                       "character (people who stay as they are go in other_people).",
        })
        optional["character_2_pronoun"] = (["auto", "her", "his", "their"], {
            "default": "auto",
            "tooltip": "Pronoun for the second character (see pronoun).",
        })
        optional["character_2_position"] = ("STRING", {
            "default": "",
            "tooltip": "Where the second person to replace is, e.g. 'the woman on the right'. "
                       "Adds 'Replace the woman on the right with <Subject 2>.'",
        })
        for i in range(1, MAX_PICTURES + 1):
            optional[f"picture_{i}_belongs_to"] = (list(OWNER_CHOICES), {
                "default": "character 1",
                "tooltip": f"Which character the picture connected to picture_{i} shows. "
                           f"Ignored while picture_{i} is not connected.",
            })
        optional["two_character_text"] = ("STRING", {
            "default": DEFAULT_TWO_CHARACTER_TEXT, "multiline": True, "dynamicPrompts": False,
            "tooltip": "Only used with two characters: a lead-in written into the description "
                       "before the 'Replace ...' sentences. The trigger word is put in front "
                       "for you. Change the wording to fit your video ('two women, both in the "
                       "foreground'). Empty = no lead-in.",
        })
        return {"required": required, "optional": optional}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "compose"
    CATEGORY = "conditioning/minimax"
    DESCRIPTION = ("Writes the structured MiniMax H3 prompt for a character-swap LoRA: the "
                   "trigger word, the new character, which reference picture supplies the "
                   "face / hair / body, and the keep-everything-else description. Optional: "
                   "where the replaced person is ('the woman on the left') and a second "
                   "character for replacing two people at once. Connect "
                   "'prompt' to MiniMax H3 Reference to Video.")

    def compose(self, trigger_word, character, pronoun="auto", other_people="",
                description="", soundscape="", character_position="", character_2="",
                character_2_pronoun="auto", character_2_position="",
                two_character_text=None, **kw):
        connected = [i for i in range(1, MAX_PICTURES + 1)
                     if kw.get(f"picture_{i}") is not None]
        roles = [kw.get(f"picture_{i}_role", "face + hair") for i in connected]
        owners = []
        for i in connected:
            choice = kw.get(f"picture_{i}_belongs_to", "character 1")
            if choice not in OWNER_CHOICES:
                raise ValueError(f"H3 Character Swap Prompt: picture_{i}_belongs_to is "
                                 f"{choice!r}; expected one of {list(OWNER_CHOICES)}")
            owners.append(OWNER_CHOICES[choice])
        prompt = build_prompt(trigger_word, character, roles, other_people,
                              description, soundscape, pronoun,
                              position=character_position, character_2=character_2,
                              pronoun_2=character_2_pronoun, position_2=character_2_position,
                              picture_owners=owners, two_character_text=two_character_text)
        two = 2 in owners
        numbering = ", ".join(
            f"picture_{i} = <Picture {n}> ({role}" + (f", character {owner}" if two else "") + ")"
            for n, (i, role, owner) in enumerate(zip(connected, roles, owners), 1))
        print(f"[H3CharacterSwapPromptSimple] {len(connected)} picture(s): {numbering}")
        return (prompt,)


NODE_CLASS_MAPPINGS = {"H3CharacterSwapPromptSimple": H3CharacterSwapPromptSimple}
NODE_DISPLAY_NAME_MAPPINGS = {"H3CharacterSwapPromptSimple": "H3 Character Swap Prompt (simple)"}
