# H3 Character Swap Prompt

A ComfyUI node that writes the structured MiniMax H3 prompt for the
[H3 character-swap LoRA](https://huggingface.co/aptech0081/h3_ref_char_replace_v1)
(trigger word `ero_swap`), plus the **CodecOPSD Ref-Row LoRA** node used in the example workflows
([below](#codecopsd-ref-row-lora)). No dependencies beyond ComfyUI.

## Install

```
cd ComfyUI/custom_nodes
git clone https://github.com/Jalen-Brunson/ComfyUI-H3-Character-Swap-Prompt
```

If the node is already installed, run `git pull --ff-only` in the pack directory. Restart ComfyUI
after installing or updating. The node needs a ComfyUI version with native MiniMax H3 support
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
keep loading. It retains the original prompt wording. Both v1.5 examples use the current node.

## Standard prompt

Set **People to replace** to match how many people you are changing. The **one** option adds
instructions for body and hair continuity, partial views, camera movement, cuts and surface details.
The **two** option uses a shorter description with an editable intro and the two position lines.
The default intro describes two women. Edit it for other pairings.

Both ask the model to follow visible speech in the source and keep offscreen voices offscreen.
In **FINAL PROMPT**, the standard description ends with this instruction.

> Every frame follows the corresponding frame of <Video 1>. The reference pictures supply character appearance only and never appear as shots in the video.

With **Extra settings** set to **custom**, typing in **Keep from the source video** replaces the
standard description, including its speech and reference instructions. Clear that field to use
the automatic wording again. Existing custom descriptions and position fields remain editable.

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

detailed_description: Preserve <Video 1>'s scene, ... Every frame follows the corresponding frame of <Video 1>. The reference pictures supply character appearance only and never appear as shots in the video.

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

The description then includes `Replace the woman on the left with <Subject 1>.`

**Two people are replaced.** Set `People to replace` to `two`, describe the second character, give both
a position, and plug the pictures in by character: the first character's pictures into the lower
inputs, the second character's from `Their pictures start at` on (for example pictures 1–5 and 6–9).
The following lines precede the closing instruction.

```
ero_swap there are 2 distinct women, keep their identities and likeness separate. Replace the woman on the left with <Subject 1>. Replace the woman on the right with <Subject 2>.
```

The first sentence comes from the `Two-person intro line`. Change it to fit your video ("a man and a
woman", "two women, both in the foreground"). The second character becomes `<Subject 2>` and the
people in `People who stay` start at `<Subject 3>`. A sentence you already typed in the "keep from the
source video" text is not added a second time.

## Example workflows

- [Simple](example_workflows/H3%20Character%20Swap%20LoRA%20v1.5%20-%20Simple.json) processes short clips in one pass.
- [Long Video (Context Windows)](example_workflows/H3%20Character%20Swap%20LoRA%20v1.5%20-%20Long%20Video%20%28Context%20Windows%29.json) uses one prompt throughout the video and needs the [TARA-H3 fork with context window support](https://github.com/Jalen-Brunson/TARA-H3). Follow the setup notes inside that workflow.

`example_workflows/H3 Character Swap LoRA v1.5 - Simple.json`: pictures (1–9) + source video + this
prompt node → native 8-step PDD with TARA-H3 (redistribute, 50% token drop) and the CodecOPSD LoRA on
the source video → video. No upscaler. The source video's sound is pinned: it is encoded, marked
"keep" and handed to the sampler, so the result plays the source sound and the model does not make a
new one (`<Audio 1>` is still given as a reference too).
It loads the v1.5 LoRA (`h3_ref_char_replace_v1.5.safetensors`). The READ ME note inside the workflow
lists every model file with its download link.

`example_workflows/archive/` holds the earlier workflows: the v1.3 workflow (the same graph with the
v1.3 LoRA), the v1.1 workflow (v1.1 LoRA; no sound pin, no CodecOPSD node) and the first workflow
(v1 LoRA, first version of the node).

Additional requirements for Simple include the following packages.

- [TARA-H3](https://github.com/alisson-anjos/TARA-H3) (tested on v0.5.1). Its redistribute mode
  with token drop needs `sageattention` and `triton`; there is no fallback without them.
- [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) to load the
  source video at 24 fps.

The Simple workflow needs ComfyUI v0.45.0 or newer: the CodecOPSD LoRA node stops with an error on
older versions (`no attribute '_run_blocks'`).

## CodecOPSD Ref-Row LoRA

**CodecOPSD Ref-Row LoRA (H3, works with TARA)** (`model/patch/minimax`), MODEL → MODEL.

[CodecOPSD](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA) (Wang et al., arXiv 2611.31184;
official code [Kiteretsu77/CodecOPSD](https://github.com/Kiteretsu77/CodecOPSD)) is a LoRA that
teaches MiniMax H3 Ref2VA to read a reference whose predictable tokens were dropped. It acts only
on the reference rows (pictures and reference videos), never on the generated video, the audio or
the text. A normal LoRA loader would change every row, so **do not load the file with one**.

- Weights: `codecopsd_minimax_h3_ref2va.safetensors` from the link above, in `models/loras`
  (MiniMax H3 community license).
- This node does **not** drop tokens. The drop comes from TARA-H3 (`reference_token_drop` on the
  TARA node, or its Reference Token Drop node), which prunes `<Video 1>` only.
- Why a separate node: the official ComfyUI node replaces every DiT block, which TARA-H3 refuses.
  This one adds the same update on the same rows by wrapping the Linear layers of each block
  (`codecopsd_refrow.py`), so TARA, the 8-step LoRA and other LoRAs keep working. Place it anywhere
  before the sampler.
- Needs ComfyUI v0.45.0 or newer.

| On the node | What it is |
|---|---|
| `lora_name` | The CodecOPSD file. |
| `strength` | `1` = as trained. `0` = off, the model passes through untouched. |
| `apply_to` | `all references (as trained)`, `reference videos only` (the example workflow: the pictures are not pruned, so they are left to the stock model) or `reference pictures only`. |

Differences from the authors' setup, so results may differ from the paper: the drop mask is TARA's
block-matching estimate instead of the x264 codec read, pictures are not pruned, and the text encoder
still reads the full references.

Each run logs `[CodecOPSD ref-row LoRA] <file> x1, <apply_to>: N reference rows in K span(s) of M packed rows`.
If another node replaces the H3 blocks with its own copy of the layers, the run stops with
`CodecOPSD ref-row LoRA reached X of 198 layers` instead of silently doing nothing.

## Test

```
python3 tests/test_prompt.py              # the prompt nodes; no ComfyUI, no GPU
python3 tests/test_codecopsd_refrow.py    # the CodecOPSD node on a tiny H3; needs the pack inside ComfyUI/custom_nodes, CPU only
```
