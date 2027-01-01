# Data

Status: approved 2026-12-27

## Allowed sources
| Source | License | Use |
|---|---|---|
| HuggingFaceFW/finetranslations, `vie_Latn` | ODC-By 1.0, plus CommonCrawl terms | Main corpus |
| Synthetic dialogue from an open teacher model | Teacher must be Apache-2.0 or MIT | Dialogue and styles |
| Synthetic dialogue from DeepSeek | Terms allow training other models | All styles |
| Tatoeba en-vi | CC BY 2.0 FR | Optional, short sentences |

A source is added only after its license is read at the origin and recorded here.

Verified 2026-12-27:
| Item | License found | Note |
|---|---|---|
| FineTranslations | ODC-By 1.0 | Covers the compilation; see the risk below |
| Tatoeba | CC BY 2.0 FR, some CC0 | Attribution required |
| LaBSE (alignment) | Apache-2.0 | |
| Gemma 4 E2B, E4B, 12B (teacher candidates) | Apache-2.0 | Repository metadata |
| Gemma 4 31B (tone examples, story writer) | Apache-2.0 | Repository metadata, 2027-01-01 |
| Qwen3.5 4B, 9B (teacher candidates) | Apache-2.0 | |
| OPUS-MT en-vi (baseline) | Apache-2.0 | |
| FLORES, FLORES+ (evaluation) | CC BY-SA 4.0 | Evaluation only, not redistributed |
| DeepSeek Terms of Use (2026-03-27) and Open Platform Terms (2026-04-29) | Outputs may train other models, if lawful | Published outputs must be marked AI-generated |

Risk: FineTranslations text comes from web crawls. ODC-By does not grant rights to the pages'
own text, and CommonCrawl's terms tell users to respect third-party rights.

Excluded: PhoMT, MTet, OpenSubtitles, outputs of services whose terms forbid training,
ncduy/mt-en-vi (MIT label over restricted sources), QED and TED (no commercial use).

Every record carries `source` and `tier` (`public` or `personal`). Building the public training
set fails if any record is `personal`.

## Web corpus
The originals are Vietnamese and the English side is machine translated. We reverse the pair,
so targets are human-written Vietnamese. The English side is smoother than real speech.

Rows are documents. The set has 221 files of about 2 GB; `python -I -m envi.data.fetch FIRST LAST`
downloads them one at a time, extracts and deletes them (6 files give about 32 million public
pairs). Run `python -I -m envi.data.web FILE.parquet` (`--limit N` for a trial). Output is
`data/web/<name>.jsonl`; the aligner is LaBSE, read from `data/models/labse`. An interrupted run
resumes when started again.
1. Split both sides into sentences; align with a permissively licensed multilingual embedding
   model. Keep one-to-one, one-to-two, and two-to-one matches.
2. Filter: language ID, length ratio, alignment score, copied text, boilerplate, adult and
   toxic spam.
3. Normalize: Unicode NFC, tone on the first vowel ("hòa", not "hoà"), punctuation, whitespace. Long dashes and `--` between words become " - ".
   Scoring applies the same rule to outputs and references.
4. Deduplicate, and remove anything overlapping a test set.

Keep each pair's document id and position, so the previous English sentences can serve as
context. Hold out whole documents and whole scenes (about 5,000 pairs from each corpus) for
validation.

Target: about 30 million pairs. A trial gave about 23 pairs per document, so one file yields
several million.

## Dataset build
`python -I -m envi.data.build public` (or `personal`) writes `train.jsonl`, `valid.jsonl` and
`stats.json` to `data/dataset/<tier>/`.
- Drops test-set lines (also from context), flagged synthetic lines, and repeats of the same pair
  in the same style; the synthetic copy wins. The public build leaves out `personal` records.
- Each record carries `prev`, up to two neighbouring English lines of its document.
- Validation holds whole documents, chosen by hash, about 5,000 pairs from each corpus.
- Files are cleaned in parallel into `parts/`, which needs about as much disk as `train.jsonl`
  until the build ends. A build started again reuses the finished parts.
- First public build: 5.37 million training pairs, 44,000 of them synthetic (0.8%); training has
  to draw synthetic lines more often than that.

## Web fiction filter
Story sites carry translated novels that are likely unlicensed. Documents from them get tier
`personal`, so the `public` build never sees them; the `personal` build keeps them.
- Detect by URL (domain and path words such as `truyen`, `ngontinh`, `tienhiep`, `convert`)
  and by content (chapter headings, fiction-style dialogue dense with such pronouns).
- A domain flagged by content is excluded as a whole, also from files extracted later
  (`data/web/<name>.domains.txt`).
- Before M3 is done, hand-check 200 kept non-neutral pairs; report how many are still fiction.
The filter lowers the risk but cannot guarantee that no unlicensed text remains.

## Style coverage in the web corpus
Rule-based count on a sample (120,000 documents, 12 of 221 files), scaled to the full set.
Rough figures; precision was only spot-checked.
| Tag | No filter | URL filter | URL + content + domain filter |
|---|---|---|---|
| `neutral` | 160 M | 150 M | 130 M |
| `formal` | 1.4 M | 1.4 M | 1.2 M |
| `younger_to_male` | 1.3 M | 0.77 M | 0.43 M |
| `older_male` | 1.2 M | 0.65 M | 0.34 M |
| `rough` | 1.4 M | 0.68 M | 0.22 M |
| `casual` | 1.9 M | 0.63 M | 0.20 M |
| `epic` | 2.8 M | 0.49 M | 0.03 M, mostly false matches |

- The strict filter removes 9% of documents and 22% of pairs. `epic` must be synthetic.
- The content rule keys partly on the pronouns being counted, so it also drops religious and
  historical text. M3 should rely on structure (headings, dialogue layout) where possible.
- Song lyric sites remain and are a copyright risk too.

## Synthetic dialogue
- Writer: DeepSeek V4.1 Flash, without thinking mode. Run it with
  `python -m envi.data.generate deepseek-flash`; the API key comes from an untracked local file.
  The run resumes where it stopped and stops at once on a bad key or an empty balance.
- One call writes a scene in plain English, a second translates it. Code picks what must vary:
  setting, situation, relationship, length, ending, and the forms of address.
- Tone examples in the translation prompt come from Gemma 4 31B (Apache-2.0). No test-set line
  may appear in a prompt.
- Owner ratings on 100 lines: 59 accepted with the first prompt, 92 after plainer English and
  examples (different English, so not a pure translation comparison).
- A second review pass changed no line, and was removed.
- The teacher writes short English scenes (game, film, streaming, everyday talk) and translates
  them. Vary genre, relationship, emotion, and length to limit repetition.
- Include cut-off lines, interjections, names, game terms, and placeholders.
- Contrast sets: the same English line rendered in every style, so the tag has to matter.
- Reject by rules (pronouns not matching the style, length, language) and spot-check by hand.

Target: 3 to 5 million pairs. Measure teacher speed first and reduce the target if needed.

## Reviewed stories
Story scenes with their Vietnamese, written and reviewed in several passes with DeepSeek and Gemma 4
31B, and brought in from outside the repository. `python -m envi stories FOLDER --skip 47 48` writes
`data/synthetic/stories/scenes.jsonl` (source `reviewed-stories`, tier `public`) and stops at the
first line that does not fit the format. Files 47 and 48 are left out: the owner judged them not
good enough. The first import gave 86,332 lines in 11,250 scenes. The import repairs two faults:
a dropped name that was only called out is put back (other such lines are flagged and not trained
on), and a casual scene using tao/mày is taken as rough. The glossary files that come
with the stories are not used yet.

## Styles
| Tag | Typical self / addressee | Use |
|---|---|---|
| `neutral` (default) | tôi / bạn | Narration, UI, general |
| `casual` | mình / cậu | Friends |
| `formal` | tôi / quý vị, ông, bà; anh, chị in workplaces | Official speech |
| `rough` | tao / mày | Hostile or very close |
| `epic` | ta / ngươi; thần or tôi / ngài, chúa công | Fantasy, myth, medieval |
| `older_male` | anh / em | An older man speaking to em |
| `younger_to_male` | em / anh | Em speaking to anh |

`epic` also means solemn, archaic wording; the pronoun follows the speaker's rank when the
context shows it. Wuxia address (tại hạ, các hạ) is not part of it.
Web pairs are tagged `neutral`, or `formal` when clear rules match. The other styles come from
synthetic data. Other kinship pairs are picked from context when possible.
Possible later styles: polite to elders, gamer slang, wuxia, southern dialect.

## Glossary data
A share of synthetic lines carries term hints (see model.md) whose Vietnamese form appears in
the target, plus lines where the hinted term must be kept unchanged.

## Augmentation
On the English side: remove punctuation or casing, add speech-recognition style errors and
fillers. Targets stay clean.
