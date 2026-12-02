# H3 Character Swap Prompt

A ComfyUI node that writes the structured MiniMax H3 prompt for the
[H3 character-swap LoRA](https://huggingface.co/aptech0081/h3_ref_char_replace_v1)
(trigger word `ero_swap`). No dependencies.

## Install

```
cd ComfyUI/custom_nodes
git clone https://github.com/Jalen-Brunson/ComfyUI-H3-Character-Swap-Prompt
```

Restart ComfyUI. The node needs a ComfyUI version with native MiniMax H3 support
(*MiniMax H3 Reference to Video*).

**H3 Character Swap Prompt** (`conditioning/minimax`)

| On the node | What it is |
|---|---|
| `Picture 1` … `Picture 9` | Connect the **same** pictures here and to *MiniMax H3 Reference to Video*. |
| `New character` | The new character in words: name or "a woman", hair, clothes, build, accessories. The trigger word is added for you. |
| `Who they replace` | Where the person to replace is in the video: `the woman on the left`, `the woman in the foreground`, `the man on the right`. Word it so it can only mean one person. Leave empty when only one person is in the video. |
| `People to replace` | `one`, or `two` to replace two people at once. `two` shows the second character's inputs (below). |
| `People who stay` | People in the source video who are **not** replaced, one per line (`a man`). |
| `Picture N is used for` | `face + hair`, `face`, `hair`, `body`, `face + body`, `hair + body`, `outfit`, `appearance` (whole look except the face). Ignored while that picture is not connected. |
| `Extra settings` | `standard` uses the built-in values. `custom` shows the trigger word, the pronouns, the "keep from the source video" text and the sound text so you can change them. |

Shown when `People to replace` is `two`:

| On the node | What it is |
|---|---|
| `Second new character` | The second new character, described like the first. |
| `Who the second one replaces` | The same for the second person: `the woman on the right`, `the woman in the background`. |
| `Their pictures start at` | Pictures before this input show the first character; this one and every one after it show the second. `Picture 6` = pictures 1–5 first character, 6–9 second. |
| `Two-person intro line` | A short lead-in written before the `Replace …` sentences. Change it to fit your video. Empty = none. |

Output `prompt` goes into the `prompt` input of the core **MiniMax H3 Reference to Video** node.

**H3 Character Swap Prompt (simple)** is the first version of the node. It is kept so saved workflows
keep loading (its inputs now carry the same plain labels) and it writes the same text; new workflows
should use the node above.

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

**One person is replaced, others stay.** List the people who stay in `People who stay`, and type where
the person to replace is in `Who they replace`:

```
Who they replace:  the woman on the left
```

Other ways to say it: `the woman in the foreground`, `the man on the right`, `the woman in the background`.
Word it so it can only mean one person.

The prompt then ends with `Replace the woman on the left with <Subject 1>.`

**Two people are replaced.** Set `People to replace` to `two`, describe the second character, give both
a position, and plug the pictures in by character: the first character's pictures into the lower
inputs, the second character's from `Their pictures start at` on (for example pictures 1–5 and 6–9).
The prompt then ends with:

```
ero_swap, two women. Keep both women's faces, hair and the action clear and separate. Replace the woman on the left with <Subject 1>. Replace the woman on the right with <Subject 2>.
```

The first sentence pair is the `Two-person intro line`; change it to fit your video ("a man and a
woman", "two women, both in the foreground"). The second character becomes `<Subject 2>` and the
people in `People who stay` start at `<Subject 3>`. A sentence you already typed in the "keep from the
source video" text is not added a second time.

## Example workflow

`example_workflows/H3 Character Swap LoRA v1.1 - Simple.json`: pictures (1–9) + source video + this
prompt node → native 8-step PDD with TARA-H3 (redistribute, 50% token drop) → video. No upscaler.
It loads the v1.1 LoRA (`h3_ref_char_replace_v1.1.safetensors`). The READ ME note inside the workflow
lists every model file with its download link.

`example_workflows/archive/` holds the first workflow (v1 LoRA, first version of the node).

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
