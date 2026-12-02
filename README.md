# H3 Character Swap Prompt

One ComfyUI node that writes the structured MiniMax H3 prompt for the
[H3 character-swap LoRA](https://huggingface.co/aptech0081/h3_ref_char_replace_v1)
(trigger word `ero_swap`). No dependencies.

## Install

```
cd ComfyUI/custom_nodes
git clone https://github.com/Jalen-Brunson/ComfyUI-H3-Character-Swap-Prompt
```

Restart ComfyUI. The node needs a ComfyUI version with native MiniMax H3 support
(*MiniMax H3 Reference to Video*).

**H3 Character Swap Prompt (simple)** (`conditioning/minimax`)

| Input | What it is |
|---|---|
| `trigger_word` | The LoRA's trigger word. Put in front of the character text for you; never added twice. |
| `character` | The new character in words: name or "a woman", hair, clothes, build, accessories. |
| `pronoun` | `auto` reads it from the character text (woman/she → her, man/he → his). |
| `other_people` | People in the source video who are **not** replaced, one per line (`a man`). |
| `picture_N_role` | What picture N is used for: `face + hair`, `face`, `hair`, `body`, `face + body`, `hair + body`, `outfit`, `appearance` (whole look except the face). |
| `description` | What the result keeps from the source video. The default asks for the same scene, camera, motion and mouth movements. |
| `soundscape` | The sound line. The default keeps the source soundtrack (`<Audio 1>`). |
| `picture_1` … `picture_9` | Connect the **same** pictures here and to *MiniMax H3 Reference to Video*. |
| `character_position` | Optional. Where the person to replace is, e.g. `the woman on the left`. Adds `Replace the woman on the left with <Subject 1>.` to the description. |
| `character_2` | Optional. A **second** new character, to replace two people at once. Empty = one character. |
| `character_2_pronoun` | Pronoun for the second character. |
| `character_2_position` | Optional. Where the second person to replace is, e.g. `the woman on the right`. |
| `picture_N_belongs_to` | Which character picture N shows: `character 1` or `character 2`. |
| `two_character_text` | A lead-in used only with two characters, written before the `Replace …` sentences. The trigger word is put in front for you. Empty = no lead-in. |

Output `prompt` goes into the `prompt` input of the core **MiniMax H3 Reference to Video** node.

## Picture numbers

Pictures are numbered `<Picture 1..N>` in the order of the **connected** picture inputs. The core
node numbers its connected `ref_image` sockets the same way, so if pictures 1, 3 and 9 are in use
they are `<Picture 1>`, `<Picture 2>` and `<Picture 3>` in both places. To leave a picture out,
bypass or disconnect its Load Image node; nothing else has to change.

## What it writes

```
subject_definitions:
<Subject 1> is ero_swap a woman with long dark hair worn down. She is wearing a white t-shirt and jeans. Her face comes exactly from <Picture 1>, and <Picture 2> shows the same face from another angle as reinforcement. Her hairstyle comes from <Picture 1>. Her body type and build come from <Picture 3>.
<Subject 2> is a man.

summary:
[reference generation] Generate <Subject 1> with the face of <Picture 1>, the hairstyle and hair color of <Picture 1> and the body type and build of <Picture 3> and <Subject 2>.

retention_analysis:
<Picture 1> (face source for <Subject 1>, hair source for <Subject 1>): partially_preserved - the facial identity and features are retained exactly; the hairstyle and color are applied to <Subject 1>.
<Picture 2> (face source for <Subject 1>): partially_preserved - the facial identity and features are retained exactly; the hair in this picture is ignored and replaced.
<Picture 3> (body source for <Subject 1>): attribute_transfer - only the body type, build, and proportions are applied to <Subject 1>; the face and hair in this picture are not used.

detailed_description: Preserve <Video 1>'s scene, ... Apply only the character changes specified in subject_definitions.

overall_soundscape: <Audio 1> is the entire soundtrack, preserving its voices and their timing; no additional sound is generated.
```

## More than one person in the video

**One person is replaced, others stay.** List the people who stay in `other_people`, and type where
the person to replace is in `character_position`:

```
character_position:  the woman on the left
```

The description then ends with `Replace the woman on the left with <Subject 1>.`

**Two people are replaced.** Describe the second character in `character_2`, give both a position,
and set `picture_N_belongs_to` to `character 2` for the second character's pictures (for example
pictures 1–5 for the first character and 6–9 for the second). The description then ends with:

```
ero_swap, two women. Keep both women's faces, hair and the action clear and separate. Replace the woman on the left with <Subject 1>. Replace the woman on the right with <Subject 2>.
```

The first sentence pair is `two_character_text`; change it to fit your video ("a man and a woman",
"two women, both in the foreground"). The second character becomes `<Subject 2>` and the people in
`other_people` start at `<Subject 3>`. A sentence you already typed in `description` is not added
a second time.

Workflows saved with the first release keep working: the new inputs are added at the end and
start at their defaults (one character, no position).

## Example workflow

`example_workflows/H3 Character Swap LoRA - Simple.json`: pictures (1–9) + source video + this
prompt node → native 8-step PDD with TARA-H3 (redistribute, 50% token drop) → video. No upscaler.
The READ ME note inside the workflow lists every model file with its download link.

It also needs:

- [TARA-H3](https://github.com/alisson-anjos/TARA-H3) (tested on v0.5.1). Its redistribute mode
  with token drop needs `sageattention` and `triton`; there is no fallback without them.
- [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) to load the
  source video at 24 fps.

Tested on ComfyUI v0.43.

## Test

```
python3 tests/test_prompt.py
```
