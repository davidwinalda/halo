# R7 Rasa AI audit

Texts tagged: 2371 (primary tagger)

## Share of texts with each habit

| Habit | raw | simple | strong |
|---|---|---|---|
| T1 Bingkai asisten: pembuka/penutup ala chatbot ("Tentu!", "Ber | 72% | 19% | 6% |
| T2 Menu/versi: memberi beberapa opsi atau versi, bukan satu jaw | 43% | 5% | 2% |
| T3 Format berlebihan: tebal, judul, daftar bernomor, tembok emo | 97% | 61% | 41% |
| T4 Klise brosur/pemasaran ("nikmati sensasi", "tak terlupakan", | 59% | 38% | 8% |
| T5 Menjelaskan berlebihan: mengulang brief, menjelaskan emosi a | 89% | 88% | 73% |
| T6 Ritme terjemahan: struktur atau ungkapan yang terasa diterje | 96% | 94% | 89% |
| T7 Register tidak pas: "Anda" di konten santai, slang dipaksaka | 91% | 76% | 66% |
| T8 Kolokasi aneh atau kata karangan: gabungan kata yang tidak d | 79% | 66% | 67% |
| T9 Kepanjangan: jauh lebih panjang dari yang wajar untuk jenis  | 41% | 18% | 11% |
| T10 Kesalahan makna: salah tangkap maksud/budaya, menambah fakta | 68% | 38% | 38% |
| NEW not yet named | 80% | 59% | 48% |

Mean native score (raw): 1.72 / 5

Mean native score (simple): 2.17 / 5

Mean native score (strong): 2.38 / 5

## Strong-prompt edits: habits left, by ctype

| ctype | texts | top habits left |
|---|---|---|
| ad_copy | 78 | T6 81%, T8 60%, T5 55%, NEW 45% |
| broadcast | 80 | T6 89%, T5 72%, T7 62%, T8 59% |
| caption | 80 | T6 92%, T5 71%, T8 69%, T7 64% |
| casual | 80 | T6 82%, T7 60%, NEW 51%, T5 49% |
| dialog | 77 | T6 97%, T5 90%, T7 86%, T8 83% |
| editorial | 79 | T6 70%, T8 54%, T5 48%, T7 47% |
| narration | 78 | T6 95%, T5 91%, T8 79%, T7 74% |
| product_desc | 80 | T6 96%, T8 84%, T5 79%, T7 55% |
| professional | 80 | T6 96%, T7 94%, T5 86%, T8 56% |
| social_post | 80 | T6 95%, T5 94%, T8 81%, T7 76% |

## Strong-prompt edits: habits left, by industry

| industry | texts | top habits left |
|---|---|---|
| E-commerce & Ritel | 63 | T6 98%, T8 83%, T5 70%, T7 59% |
| F&B | 80 | T6 95%, T8 91%, T5 84%, T7 74% |
| Fashion & Kecantikan | 64 | T6 86%, T8 83%, T7 72%, T5 59% |
| Kesehatan & Wellness | 64 | T6 94%, T5 83%, T8 70%, T7 66% |
| Layanan Publik / Pemerintah | 64 | T6 80%, T5 75%, T7 62%, T3 47% |
| Media & Hiburan | 62 | T6 89%, T8 79%, T5 79%, T7 65% |
| Pendidikan | 62 | T6 98%, T5 77%, T7 76%, T8 73% |
| Perbankan & Keuangan | 63 | T6 92%, T5 76%, T8 48%, NEW 43% |
| Teknologi & Fintech | 63 | T6 84%, T5 68%, T7 63%, T8 57% |
| Travel & Hospitality | 64 | T6 94%, T8 86%, T5 81%, T7 75% |
| e-commerce & ritel | 16 | T6 94%, T5 69%, T7 56%, T10 38% |
| fashion & kecantikan | 16 | T6 94%, T8 81%, T7 81%, T5 75% |
| kesehatan & wellness | 16 | T6 56%, T7 50%, T5 31%, T10 31% |
| layanan publik / pemerintah | 16 | T7 44%, T6 38%, NEW 31%, T5 25% |
| media & hiburan | 16 | T7 100%, T8 88%, T6 88%, T5 81% |
| pendidikan | 16 | T6 88%, T8 81%, T7 81%, T5 62% |
| perbankan & keuangan | 16 | T6 88%, T7 50%, T5 50%, NEW 31% |
| teknologi & fintech | 15 | T5 100%, T6 93%, T8 73%, T7 60% |
| travel & hospitality | 16 | T6 100%, T7 88%, T5 88%, NEW 56% |

## Strong-prompt edits: habits left, by generator

| generator | texts | top habits left |
|---|---|---|
| deepseek-v4.1-flash | 100 | T6 88%, T5 71%, T7 66%, T8 60% |
| gemini-3.8-flash | 100 | T6 93%, T5 82%, T8 76%, T7 64% |
| glm-5.3 | 96 | T6 89%, T5 74%, T7 64%, T8 61% |
| gpt-5.4-mini | 100 | T6 86%, T5 72%, T7 64%, T8 63% |
| gpt-oss-120b | 100 | T6 92%, T5 77%, T8 74%, T7 73% |
| kimi-k3 | 100 | T6 92%, T5 77%, T7 67%, T8 66% |
| mistral-medium-3.5 | 100 | T6 89%, T7 74%, T8 70%, T5 69% |
| qwen3.8-27b | 96 | T6 86%, T8 66%, T5 66%, T7 56% |

## Tagger agreement (same text, both taggers)

| Habit | both | only primary | only second |
|---|---|---|---|
| T1 | 85 | 27 | 2 |
| T2 | 47 | 11 | 7 |
| T3 | 171 | 31 | 17 |
| T4 | 83 | 27 | 37 |
| T5 | 143 | 118 | 9 |
| T6 | 250 | 35 | 9 |
| T7 | 195 | 44 | 25 |
| T8 | 176 | 39 | 36 |
| T9 | 55 | 16 | 94 |
| T10 | 91 | 59 | 34 |
| NEW | 142 | 48 | 53 |

## NEW habits: 2738 flags → r7/new_habits.json (clustered separately)

## Human control (added after first look)
200 real human texts (study corpus by matching kind + 20 r/indonesia comments), same tagger, no brief.
Rates: T1 0% · T2 0% · T3 4% · T4 16% · T5 8% · T6 53% · T7 32% · T8 43% · T9 4% · T10 2% · NEW 44% · native score 2.73/5.
→ The tagger (DeepSeek-V4.1-Flash, thinking off) over-flags. Report habits as GAP = edit rate − human rate.

| Habit | strong-prompt edits | human | gap |
|---|---|---|---|
| T5 over-explaining | 73% | 8% | +65 (caveat: second tagger agrees less on T5) |
| T3 format | 41% | 4% | +37 |
| T6 translated rhythm | 89% | 53% | +36 |
| T10 meaning | 38% | 2% | +36 (caveat: human texts had no brief to compare) |
| T7 register | 66% | 32% | +34 |
| T8 odd collocations | 67% | 43% | +24 |
| T9 length | 11% | 4% | +7 |
| T4 clichés | 8% | 16% | −8 (strong prompt already fixes) |
| T1 / T2 | 6% / 2% | 0% / 0% | small |

NEW clusters (r7/new_clusters.json): largest gaps are template openers/closers (+9), fake urgency/hype (+3),
script problems: info-dump dialog, CTA in chorus, stage directions (+2, concentrated in dialog/narration).
"Forced rhyme" (rima dipaksakan, 56 flags) has gap ≈ 0 vs human → artifact of the example name in the tag prompt (priming).
