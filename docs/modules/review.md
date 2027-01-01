# Review tool

Status: built 2026-12-27

`python -m envi.review` opens a page on this computer only, for checking synthetic lines by hand.
It reads `data/synthetic/deepseek-flash/scenes.jsonl`, or the file given to it.

## Use
- A page holds whole scenes in file order, at least 100 lines. New scenes are added at the end,
  so earlier pages keep their number.
- Each scene starts with a `#` line: setting, situation, relationship and forms of address,
  rebuilt from the scene id. It is left out if the speakers' names do not match, and ignored
  when pasted back.
- Copy the page, correct it anywhere (an editor or another model), paste it back, preview, save.
  Pasting only the corrected lines works too.
- Row format: `id ||| style ||| speaker ||| english ||| vietnamese`. English and Vietnamese may
  change, and the speaker may become another character of the same scene.
- "Reviewed" is a mark per page. A page that gains lines afterwards counts as not reviewed.

## Keeping the data safe
- One bad row (wrong part count, unknown or repeated id, changed style, a speaker not in the scene, empty text,
  line break) and nothing is written.
- Only edited lines are rewritten; a corrected line loses its flags, so the dataset build takes it.
- The new file is written aside, read back, then swapped in. A save stops if the file changed
  meanwhile. Do not generate into the same file while reviewing.

Next to the data file:
| File | Content |
|---|---|
| `reviewed.json` | Reviewed pages |
| `edits.jsonl` | Every saved change with the old text |
| `scenes.original.jsonl` | The file before the first change |
| `backups/` | The file before each of the last 20 saves |

After reviewing, build the dataset again (see [data.md](data.md)). Do not rebuild while a
training run that may be resumed is using the dataset.
