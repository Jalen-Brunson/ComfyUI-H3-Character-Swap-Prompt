"""H3 Character Swap Prompt.

Writes the five-section MiniMax H3 reference prompt for a character swap:

    subject_definitions / summary / retention_analysis /
    detailed_description / overall_soundscape

Two nodes share the same reference format:

    H3CharacterSwapPrompt        the current node: plain labels, one row per picture, the
                                 second character behind a one / two switch
    H3CharacterSwapPromptSimple  the first node, kept so saved workflows keep loading

Each node has nine optional picture inputs. Pictures are numbered in the order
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

# Standard wording for the current node. The original Simple node keeps its saved defaults.
SOURCE_SCENE = (
    "Preserve <Video 1>'s scene, background, lighting, framing, camera movement, and action "
    "timing. Match its body poses, gestures, head movements, gaze, facial expressions, and "
    "mouth movements throughout the shot. Apply only the character changes specified in "
    "subject_definitions.")
SINGLE_CONTINUITY = (
    "Keep each replacement character's build, proportions and skin tone consistent across "
    "cuts, zooms and angle changes. When a face is hidden, match every visible part of the "
    "person to the same character. Use the body reference assigned to that character when "
    "available. Preserve the source crop and occlusions. During a pan or tilt, let faces "
    "enter and leave the frame continuously as they do in <Video 1>. Keep the source "
    "background and cut only where <Video 1> cuts. Each replacement character's hairstyle, "
    "hair color and texture extend continuously from the scalp to the ends of every visible "
    "strand. All hair belonging to the original character is replaced, including loose "
    "strands, hair resting on surrounding surfaces and hair extending beyond the character's "
    "silhouette. Preserve the underlying environment. Preserve existing surface details and "
    "transient visual effects exactly as observed in <Video 1>, matching their original "
    "location, shape, quantity and timing. Do not embellish, amplify or independently "
    "simulate these effects.")
SOURCE_SPEECH = (
    "Lip and mouth movements come only from <Video 1>: a person on screen speaks only while "
    "the matching person in <Video 1> is speaking. Voices in <Audio 1> from people outside "
    "the frame are heard, but no one on screen speaks, mouths, or lip-syncs them.")
SOURCE_FRAMES = (
    "Every frame follows the corresponding frame of <Video 1>. The reference pictures supply "
    "character appearance only and never appear as shots in the video.")
TWO_PERSON_INTRO = "there are 2 distinct women, keep their identities and likeness separate."

OWNER_CHOICES = {"character 1": 1, "character 2": 2}

# the current node: pictures from this socket on belong to the second character
PICTURE_START_CHOICES = [f"Picture {i}" for i in range(2, MAX_PICTURES + 1)]
DEFAULT_PICTURE_START = "Picture 6"
PRONOUN_CHOICES = ["auto", "her", "his", "their"]

HINT_CHARACTER = ("Describe the new character: a name or \"a woman\", hair, clothes, build, "
                  "accessories.\nExample: mara with brown hair in a ponytail. She is wearing a "
                  "red dress.")
HINT_CHARACTER_2 = ("Describe the SECOND new character the same way.\nExample: kira with short "
                    "blonde hair. She is wearing a green coat.")
HINT_OTHER_PEOPLE = ("People who stay as they are (NOT replaced), one per line.\nExample: a man\n"
                     "Leave empty for a solo video.")
HINT_POSITION = ("Who they replace: say where that person is in the video.\n"
                 "e.g.  the woman on the left  /  the woman in the foreground\n"
                 "Leave empty if only one person is in the video.")
HINT_POSITION_2 = ("Who the second one replaces: say where that person is.\n"
                   "e.g.  the woman on the right  /  the woman in the background")
POSITION_TOOLTIP = ("Which person in the source video {who} replaces. Say where that person is, "
                    "in a few words, so it can only mean one person. Examples: 'the woman on the "
                    "left', 'the woman in the foreground', 'the woman in the background', 'the man "
                    "on the right', 'the man in the middle'. The prompt then gets the sentence "
                    "'Replace the woman on the left with <Subject {n}>.'")
HINT_DESCRIPTION = "What the result keeps from the source video. Empty = the built-in text."
HINT_SOUNDSCAPE = "The sound line. Empty = keep the source video's soundtrack."
HINT_INTRO = "Short line written before the 'Replace ...' sentences. Empty = none."
ROLE_TOOLTIP = ("face + hair = face and hairstyle from this picture; face = face only (hair comes "
                "from another picture or the text); body = body type and build only; outfit = "
                "clothes only; appearance = the whole look except the face.")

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
                 picture_owners=None, two_character_text=None, ending=""):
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
        raise ValueError("H3 Character Swap Prompt: 'New character' is empty. Describe the new "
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
                         "'character 2', but 'Second new character' is empty. Describe the "
                         "second character, or set that picture back to 'character 1'.")
    if two and 2 not in owners:
        raise ValueError("H3 Character Swap Prompt: the second new character has no "
                         "picture. Set 'Picture N shows' to 'character 2' for their pictures. "
                         "A person who is NOT replaced goes in 'People who stay' instead.")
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
    if ending:
        desc += " " + ending

    sound = re.sub(r"\s+", " ", soundscape or "").strip() or DEFAULT_SOUNDSCAPE
    return ("subject_definitions:\n" + "\n".join(sd_lines) + "\n\n"
            "summary:\n" + summary + "\n\n"
            "retention_analysis:\n" + "\n".join(ra_lines) + "\n\n"
            "detailed_description: " + desc + "\n\n"
            "overall_soundscape: " + sound)


def compose_swap_prompt(connected, roles, character, replaces="", other_people="", second=None,
                        trigger_word=DEFAULT_TRIGGER, pronoun="auto", description="",
                        soundscape=""):
    """The current node's inputs -> (prompt, one log line).

    connected: socket numbers (1..9) of the connected pictures, ascending.
    roles: one dropdown label per connected picture, same order.
    second: None for one new character, else a dict with character, replaces,
            first_picture (socket number: pictures from there on are the second
            character's), pronoun, intro (None = the default lead-in, '' = none)."""
    connected, roles = list(connected), list(roles)
    if not _one_line(character):
        raise ValueError("H3 Character Swap Prompt: 'New character' is empty. Describe the new "
                         "character, e.g. \"mara with brown hair in a ponytail. She is wearing "
                         "a red dress.\"")
    owners = [1] * len(connected)
    extra = {}
    if second is not None:
        if not _one_line(second.get("character")):
            raise ValueError("H3 Character Swap Prompt: 'People to replace' is set to two, but "
                             "'Second new character' is empty. Describe the second character, "
                             "or set 'People to replace' back to one.")
        first = int(second.get("first_picture") or 0)
        if not 2 <= first <= MAX_PICTURES:
            raise ValueError(f"H3 Character Swap Prompt: '{IN_FIRST_PICTURE}' must "
                             f"be Picture 2 to Picture {MAX_PICTURES}, got {first!r}")
        owners = [2 if i >= first else 1 for i in connected]
        if connected and 2 not in owners:
            raise ValueError("H3 Character Swap Prompt: the second new character has no "
                             f"picture. Their pictures start at Picture {first}, but no "
                             f"picture from Picture {first} on is in use (a bypassed Load "
                             "Image counts as not connected). Load their pictures there, or "
                             f"lower '{IN_FIRST_PICTURE}'.")
        if connected and 1 not in owners:
            raise ValueError("H3 Character Swap Prompt: the first new character has no "
                             f"picture. The second one's pictures start at Picture {first}, "
                             "and no picture before it is in use (a bypassed Load Image "
                             "counts as not connected). Load the first character's pictures "
                             f"into the lower numbers, or raise '{IN_FIRST_PICTURE}'.")
        extra = dict(character_2=second["character"], pronoun_2=second.get("pronoun", "auto"),
                     position_2=second.get("replaces", ""),
                     two_character_text=second.get("intro"))
    ending = ""
    if not (description or "").strip():
        parts = [SOURCE_SCENE]
        if second is None:
            parts.append(SINGLE_CONTINUITY)
        parts.append(SOURCE_SPEECH)
        description = " ".join(parts)
        ending = SOURCE_FRAMES
    prompt = build_prompt(trigger_word, character, roles, other_people, description, soundscape,
                          pronoun, position=replaces, picture_owners=owners, ending=ending, **extra)
    numbering = ", ".join(
        f"Picture {i} = <Picture {n}> ({role}" + (f", character {owner}" if second else "") + ")"
        for n, (i, role, owner) in enumerate(zip(connected, roles, owners), 1))
    return prompt, f"{len(connected)} picture(s): {numbering}"


class H3CharacterSwapPromptSimple:
    """The first node. Its inputs keep their names and order (saved workflows store widget
    values by position); only the labels and the example hints were added."""

    @classmethod
    def INPUT_TYPES(cls):
        roles = list(ROLE_CHOICES)
        required = {
            "trigger_word": ("STRING", {
                "default": DEFAULT_TRIGGER, "display_name": "LoRA trigger word",
                "tooltip": "The LoRA's trigger word. It is put in front of the character "
                           "text for you (not added twice if you already typed it). "
                           "Empty = no trigger word.",
            }),
            "character": ("STRING", {
                "default": DEFAULT_CHARACTER, "multiline": True, "dynamicPrompts": False,
                "display_name": "New character", "placeholder": HINT_CHARACTER,
                "tooltip": "The NEW character in words: a name or 'a woman', hair, clothes, "
                           "build, accessories. Example: \"mara with brown hair half up in "
                           "a claw clip. She's wearing a black dress. She has large hoop "
                           "earrings.\" Say what the pictures cannot show (clothes for this "
                           "scene, hairstyle for this scene).",
            }),
            "pronoun": (PRONOUN_CHOICES, {
                "default": "auto", "display_name": "Pronoun",
                "tooltip": "Used in 'Her face comes exactly from <Picture 1>'. auto = picked "
                           "from the character text (woman/she -> her, man/he -> his, "
                           "otherwise their).",
            }),
            "other_people": ("STRING", {
                "default": "", "multiline": True, "dynamicPrompts": False,
                "display_name": "People who stay", "placeholder": HINT_OTHER_PEOPLE,
                "tooltip": "People in the source video who are NOT replaced, one per line, "
                           "e.g. 'a man'. Each becomes the next <Subject N> and stays as in "
                           "the source. Leave empty for a solo video.",
            }),
        }
        for i in range(1, MAX_PICTURES + 1):
            required[f"picture_{i}_role"] = (roles, {
                "default": roles[0], "display_name": f"Picture {i} is used for",
                "tooltip": f"What Picture {i} is used for. " + ROLE_TOOLTIP +
                           f" Ignored while Picture {i} is not connected.",
            })
        required["description"] = ("STRING", {
            "default": DEFAULT_DESCRIPTION, "multiline": True, "dynamicPrompts": False,
            "display_name": "Keep from the source video", "placeholder": HINT_DESCRIPTION,
            "tooltip": "What the result keeps from the source video (<Video 1>). The default "
                       "text asks for the same scene, camera, motion and mouth movements with "
                       "only the character changed. Empty = the default text.",
        })
        required["soundscape"] = ("STRING", {
            "default": DEFAULT_SOUNDSCAPE, "multiline": True, "dynamicPrompts": False,
            "display_name": "Sound", "placeholder": HINT_SOUNDSCAPE,
            "tooltip": "The sound line. The default keeps the source video's soundtrack "
                       "(<Audio 1>). Empty = the default text.",
        })
        optional = {
            f"picture_{i}": ("IMAGE", {
                "display_name": f"Picture {i}",
                "tooltip": "Connect the SAME picture here and to MiniMax H3 Reference to "
                           "Video. Only tells this node the picture exists; pictures are "
                           "numbered <Picture 1..N> in the order of the connected inputs. "
                           "Bypass or disconnect a Load Image node to leave it out.",
            }) for i in range(1, MAX_PICTURES + 1)
        }
        # Everything below was added after the first release. It is appended LAST (saved
        # workflows store widget values by position) and optional (old API prompts stay valid).
        optional["character_position"] = ("STRING", {
            "default": "", "display_name": "Who they replace", "placeholder": HINT_POSITION,
            "tooltip": POSITION_TOOLTIP.format(who="the new character", n=1) +
                       " Empty = no sentence (fine when only one person is in the video).",
        })
        optional["character_2"] = ("STRING", {
            "default": "", "multiline": True, "dynamicPrompts": False,
            "display_name": "Second new character", "placeholder": HINT_CHARACTER_2,
            "tooltip": "A SECOND new character, to replace two people at once. Describe them "
                       "like the first one; the trigger word is added for you. Then set "
                       "'Picture N shows' to 'character 2' for their pictures. Empty = one "
                       "character (people who stay as they are go in 'People who stay').",
        })
        optional["character_2_pronoun"] = (PRONOUN_CHOICES, {
            "default": "auto", "display_name": "Second one's pronoun",
            "tooltip": "Pronoun for the second character (see Pronoun).",
        })
        optional["character_2_position"] = ("STRING", {
            "default": "", "display_name": "Who the second one replaces",
            "placeholder": HINT_POSITION_2,
            "tooltip": POSITION_TOOLTIP.format(who="the second new character", n=2),
        })
        for i in range(1, MAX_PICTURES + 1):
            optional[f"picture_{i}_belongs_to"] = (list(OWNER_CHOICES), {
                "default": "character 1", "display_name": f"Picture {i} shows",
                "tooltip": f"Which new character Picture {i} shows. Only matters when two "
                           f"people are replaced. Ignored while Picture {i} is not connected.",
            })
        optional["two_character_text"] = ("STRING", {
            "default": DEFAULT_TWO_CHARACTER_TEXT, "multiline": True, "dynamicPrompts": False,
            "display_name": "Two-person intro line", "placeholder": HINT_INTRO,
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
    DEPRECATED = True          # still loads and runs; "H3 Character Swap Prompt" replaces it
    DESCRIPTION = ("The first version of this node, kept so saved workflows keep working. New "
                   "workflows: use 'H3 Character Swap Prompt'. Writes the structured MiniMax "
                   "H3 prompt for a character-swap LoRA: the "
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
                raise ValueError(f"H3 Character Swap Prompt: 'Picture {i} shows' is "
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


# ---- the current node -------------------------------------------------------------------
# Two switches show and hide inputs with ComfyUI's own "dynamic combo" (newer node API only):
# "People to replace" (one / two) and "Extra settings" (standard / custom). The frontend labels
# an input revealed by a switch with its id, so those ids are written as the labels themselves.
# Without that API (tests outside ComfyUI, an old ComfyUI) the first node above still registers.
IN_CHARACTER_2 = "Second new character"
IN_REPLACES_2 = "Who the second one replaces"
IN_FIRST_PICTURE = "Their pictures start at"
IN_INTRO = "Two-person intro line"
IN_TRIGGER = "LoRA trigger word"
IN_PRONOUN = "Pronoun"
IN_PRONOUN_2 = "Pronoun of the second one"
IN_DESCRIPTION = "Keep from the source video"
IN_SOUNDSCAPE = "Sound"


def swap_prompt_from_inputs(character, replaces="", people=None, other_people="", extra=None,
                            pictures=None, roles=None):
    """The current node's inputs, as ComfyUI hands them over -> (prompt, one log line).

    people: {"people": "one"} or {"people": "two", <the second character's inputs>}
    extra:  {"extra": "standard"} or {"extra": "custom", <trigger word, pronouns, texts>}
    pictures: {1..9: connected or not}, roles: {1..9: dropdown label}"""
    people, extra = dict(people or {}), dict(extra or {})
    pictures, roles = pictures or {}, roles or {}
    connected = [i for i in range(1, MAX_PICTURES + 1) if pictures.get(i) is not None]
    custom = extra.get("extra") == "custom"

    def setting(key, default):
        return extra.get(key, default) if custom else default

    second = None
    if people.get("people") == "two":
        start = people.get(IN_FIRST_PICTURE, DEFAULT_PICTURE_START)
        if start not in PICTURE_START_CHOICES:
            raise ValueError(f"H3 Character Swap Prompt: '{IN_FIRST_PICTURE}' is {start!r}; "
                             f"expected one of {PICTURE_START_CHOICES}")
        intro = people.get(IN_INTRO, TWO_PERSON_INTRO)
        if intro == TWO_PERSON_INTRO:
            intro = with_trigger(setting(IN_TRIGGER, DEFAULT_TRIGGER), intro)
        second = dict(character=people.get(IN_CHARACTER_2, ""),
                      replaces=people.get(IN_REPLACES_2, ""),
                      first_picture=int(start.split()[-1]),
                      pronoun=setting(IN_PRONOUN_2, "auto"),
                      intro=intro)
    return compose_swap_prompt(
        connected, [roles.get(i, "face + hair") for i in connected], character, replaces,
        other_people, second, setting(IN_TRIGGER, DEFAULT_TRIGGER), setting(IN_PRONOUN, "auto"),
        setting(IN_DESCRIPTION, ""), setting(IN_SOUNDSCAPE, ""))


try:
    from comfy_api.latest import io as _io
    if not hasattr(_io, "DynamicCombo"):
        _io = None
        print("[H3CharacterSwapPrompt] this ComfyUI is too old for 'H3 Character Swap Prompt' "
              "(no dynamic inputs); only 'H3 Character Swap Prompt (simple)' is available.")
except Exception:          # outside ComfyUI (the tests), or a ComfyUI without the newer node API
    _io = None

if _io is not None:
    class H3CharacterSwapPrompt(_io.ComfyNode):
        @classmethod
        def define_schema(cls):
            io = _io
            second = [
                io.String.Input(
                    IN_CHARACTER_2, multiline=True, default="", placeholder=HINT_CHARACTER_2,
                    dynamic_prompts=False,
                    tooltip="The SECOND new character, described like the first one. The "
                            "trigger word is added for you. They become <Subject 2>."),
                io.String.Input(
                    IN_REPLACES_2, multiline=True, default="", placeholder=HINT_POSITION_2,
                    dynamic_prompts=False,
                    tooltip=POSITION_TOOLTIP.format(who="the second new character", n=2)),
                io.Combo.Input(
                    IN_FIRST_PICTURE, options=PICTURE_START_CHOICES,
                    default=DEFAULT_PICTURE_START,
                    tooltip="Pictures BEFORE this input show the first new character; this "
                            "input and every one after it show the second. Example: Picture 6 "
                            "= Pictures 1-5 are the first character, 6-9 the second. So plug "
                            "the first character's pictures into the lower numbers."),
                io.String.Input(
                    IN_INTRO, multiline=True, default=TWO_PERSON_INTRO,
                    placeholder=HINT_INTRO, dynamic_prompts=False,
                    tooltip="A lead-in written into the prompt before the 'Replace ...' "
                            "sentences. The trigger word is put in front for you. Change the "
                            "wording to fit your video ('a man and a woman', 'two women, both "
                            "in the foreground'). Empty = no lead-in."),
            ]
            custom = [
                io.String.Input(
                    IN_TRIGGER, default=DEFAULT_TRIGGER,
                    tooltip="The LoRA's trigger word. It is put in front of the character "
                            "text for you (not added twice if you already typed it). Empty = "
                            "no trigger word."),
                io.Combo.Input(
                    IN_PRONOUN, options=PRONOUN_CHOICES, default="auto",
                    tooltip="Used in 'Her face comes exactly from <Picture 1>'. auto = picked "
                            "from the character text (woman/she -> her, man/he -> his, "
                            "otherwise their)."),
                io.Combo.Input(
                    IN_PRONOUN_2, options=PRONOUN_CHOICES, default="auto",
                    tooltip="The same for the second new character. Only used when 'People "
                            "to replace' is two."),
                io.String.Input(
                    IN_DESCRIPTION, multiline=True, default="",
                    placeholder=HINT_DESCRIPTION, dynamic_prompts=False,
                    tooltip="Leave blank for the one- or two-person description, including "
                            "source speech timing and reference picture instructions. Typed text "
                            "replaces that description. The intro and positions still apply."),
                io.String.Input(
                    IN_SOUNDSCAPE, multiline=True, default=DEFAULT_SOUNDSCAPE,
                    placeholder=HINT_SOUNDSCAPE, dynamic_prompts=False,
                    tooltip="The sound line. The built-in text keeps the source video's "
                            "soundtrack (<Audio 1>). Empty = the built-in text."),
            ]
            inputs = [
                io.Image.Input(
                    f"picture_{i}", display_name=f"Picture {i}", optional=True,
                    tooltip="Connect the SAME picture here and to MiniMax H3 Reference to "
                            "Video. Only tells this node the picture exists; pictures are "
                            "numbered <Picture 1..N> in the order of the connected inputs. "
                            "Bypass or disconnect a Load Image node to leave it out.")
                for i in range(1, MAX_PICTURES + 1)
            ]
            inputs += [
                io.String.Input(
                    "character", display_name="New character", multiline=True,
                    default=DEFAULT_CHARACTER, placeholder=HINT_CHARACTER, dynamic_prompts=False,
                    tooltip="The NEW character in words: a name or 'a woman', hair, clothes, "
                            "build, accessories. Example: \"mara with brown hair half up in a "
                            "claw clip. She's wearing a black dress. She has large hoop "
                            "earrings.\" Say what the pictures cannot show (clothes for this "
                            "scene, hairstyle for this scene). The trigger word is added for "
                            "you."),
                io.String.Input(
                    "replaces", display_name="Who they replace", multiline=True, default="",
                    placeholder=HINT_POSITION, dynamic_prompts=False,
                    tooltip=POSITION_TOOLTIP.format(who="the new character", n=1) +
                            " Leave empty when only one person is in the video."),
                io.DynamicCombo.Input(
                    "people", display_name="People to replace",
                    options=[io.DynamicCombo.Option("one", []),
                             io.DynamicCombo.Option("two", second)],
                    tooltip="one = one new character. two = replace two people at once: the "
                            "inputs for the second new character appear below."),
                io.String.Input(
                    "other_people", display_name="People who stay", multiline=True, default="",
                    placeholder=HINT_OTHER_PEOPLE, dynamic_prompts=False,
                    tooltip="People in the source video who are NOT replaced, one per line, "
                            "e.g. 'a man'. They stay as in the source. Leave empty for a solo "
                            "video."),
            ]
            inputs += [
                io.Combo.Input(
                    f"picture_{i}_role", options=list(ROLE_CHOICES), default=list(ROLE_CHOICES)[0],
                    display_name=f"Picture {i} is used for",
                    tooltip=f"What Picture {i} is used for. " + ROLE_TOOLTIP +
                            f" Ignored while Picture {i} is not connected.")
                for i in range(1, MAX_PICTURES + 1)
            ]
            inputs.append(io.DynamicCombo.Input(
                "extra", display_name="Extra settings",
                options=[io.DynamicCombo.Option("standard", []),
                         io.DynamicCombo.Option("custom", custom)],
                tooltip=f"standard = trigger word {DEFAULT_TRIGGER}, pronouns picked from the "
                        "character text, and the built-in 'keep everything else' and sound "
                        "text. custom = shows these settings below so you can change them. "
                        "Back on standard, the built-in values are used again."))
            return io.Schema(
                node_id="H3CharacterSwapPrompt",
                display_name="H3 Character Swap Prompt",
                category="conditioning/minimax",
                description="Writes the structured MiniMax H3 prompt for a character-swap "
                            "LoRA. Describe the new character, say who they replace, and pick "
                            "what each connected picture is used for (face, hair, body, "
                            "outfit). Set 'People to replace' to two to swap two people at "
                            "once. Connect 'prompt' to MiniMax H3 Reference to Video, and the "
                            "SAME pictures to both nodes.",
                inputs=inputs,
                outputs=[io.String.Output(display_name="prompt")],
            )

        @classmethod
        def execute(cls, character, people=None, replaces="", other_people="", extra=None, **kw):
            numbers = range(1, MAX_PICTURES + 1)
            prompt, line = swap_prompt_from_inputs(
                character, replaces, people, other_people, extra,
                pictures={i: kw.get(f"picture_{i}") for i in numbers},
                roles={i: kw.get(f"picture_{i}_role", "face + hair") for i in numbers})
            print(f"[H3CharacterSwapPrompt] {line}")
            return _io.NodeOutput(prompt)

    NODE_CLASS_MAPPINGS["H3CharacterSwapPrompt"] = H3CharacterSwapPrompt
    NODE_DISPLAY_NAME_MAPPINGS["H3CharacterSwapPrompt"] = "H3 Character Swap Prompt"
