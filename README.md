# FTEC5660 / SEEM5660 · Individual Homework 04

## Homework 4 solution

The task is to answer short questions from annual reports, earnings calls and broker research, with at most five passages available to a fixed generator. On the 60 public questions, the selected system (V8) retrieved all required facts for **38 of the 46 answerable questions** and returned a correct final answer for **52 of 60 questions**. These measure different outcomes. The public set informed development and version selection. A separately frozen synthetic corpus tests where the same decisions fail.

### System architecture

![V8 pipeline showing document indexing, the retrieval and abstention paths, and the fixed generator](experiments/submission/pipeline.svg)

Each HTML report supplies its own metadata and passages. Serializing tables before splitting gives a financial value a chance to travel with its row and period. A single BM25 index scores passages across the corpus. At retrieval time, the parsed question first informs a conservative abstention decision. Retained queries use issuer identity to select candidates and three bounded preferences to resolve competition among reports, periods and line items. For an explicit choice between two issuers, both can contribute evidence to the five passages. The teacher's generator sees the question, the selected text and its metadata. An empty retrieval returns `NOT_FOUND` locally and skips the model. The teacher Runner also calls the parser separately for grading before it builds the index. [Frozen implementation](hw4.py)

### Implementation

| Function | Design and rationale |
|---|---|
| `table_to_text` | Resolve row and column spans within each row group. Retain the caption and serialize each row with its label, column headers and original cell values. Repeat a label when wrapping between cells. This preserves the distinction between adjacent years that flattening an HTML table can erase. |
| `chunk_document` | Extract the legal subject, report year and document type from the report heading and title information. Attach these and the source filename to each chunk. Replace each top-level table with its serialization, then apply a recursive character splitter to the document text. The 1,500-character setting enforces the assignment limit. A 200-character overlap budget gives adjacent chunks some shared context. Keeping both settings from B0 also isolates the effect of table serialization. The finer V2 boundaries were tested and discarded. |
| `parse_query` | Extract target issuers from grammatical roles, possessives and comparison constructions, including names absent from the corpus. Extract a uniquely stated year, otherwise return `None`. Recognize call and broker language and default to an annual report. Parsing is independent of the index. The requested year can precede a report year in a comparative column or follow it in a forecast. |
| `build_index` | Rebuild one in-memory BM25Okapi index from chunk bodies using `lower().split()`, with `k1=1.5`, `b=0.75` and `epsilon=0.25`. Lexical retrieval complies with the assignment's embedding prohibition. Scoring on the full corpus keeps the same term and length statistics when the candidate set changes. |
| `retrieve` | Check evidence availability first. For retained queries, match normalized issuer names against document subjects. A reliable pair uses the union of both subjects' chunks. An incomplete or ambiguous match falls back to the whole corpus. Rank by the score below, apply the two-issuer rule where applicable, and return the original chunks. Deterministic student-side decisions make rankings reproducible and incur zero student model calls. |

**Scoring.** Let *b* denote a chunk's full-corpus BM25 score. Within the query's candidate set, let *D* be the difference between the 90th and 10th percentiles of those raw scores, using inclusive linear interpolation. A singleton or constant-score set has zero spread. For each candidate, the score before the five-passage selection is

```text
score = b + D × (w_type × type_match + year_strength / 8 + row_match / 4)
```

- **Document type.** When the parser returns at least one company, a matching annual report receives a weight of 1/16, and a matching earnings call or research report receives 1/8. Other candidates receive zero for this term. The smaller annual-report preference accounts for its use as the parser's default.
- **Evidence year.** A locally matched table field has strength 1. A qualifying prose match has strength 0.5. The maximum qualifying strength is used once per chunk. The rule checks the requested period, actual/forecast/previous-estimate status and overlap with the requested terms. An unavailable or unmatched query year gives zero. This allows, for example, an FY2023 value in the comparative column of an FY2024 report.
- **Financial row.** For a resolved issuer scope and a recognized financial intent, one qualifying cell sets the binary row indicator. The feature binds the original caption, header path, row label and numeric field within the chunk. It checks such qualifiers as segment or region, stated units and period where applicable. Repeated qualifying rows do not accumulate bonuses. All three bonuses use the query's score spread, so a negative BM25 score can still receive a positive preference. Equal final scores retain corpus order.

**Selection and abstention.** For an explicit choice between two distinctly matched issuers, take each side's best two distinct chunks, fill unused seats from the remaining joint ranking, then present the selection in score order. All other retained queries use the ordinary top five. The abstention gate can reject a clearly absent named subject, an unsupported earlier period with corroborating multi-year evidence, or an explicitly undisclosed metric under narrow conditions. It checks for peer mentions, historical comparatives and uncertainty about periods. A weak score alone does not establish absence. Keeping uncertain queries gives the generator an opportunity to answer from evidence or return `NOT_FOUND`. A false rejection removes that opportunity.

### Ablation study

Each row uses the same 40 public reports, questions, teacher scoring code and fixed generator. Recall@5 requires **every** fact group to have an allowed source and the original printed value in a returned chunk. Answer accuracy includes the 14 unanswerable questions. The score covers the 75 automatically graded points. Totals use unrounded components. Costs are teacher estimates and times are elapsed process wall times. The recorded calls are generator usage callbacks. The number of HTTP attempts, including client retries, is unknown.

**Main chain**

| Version | Parent | Change | Recall@5 / 46 | Correct / 60 | Score / 75 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | — | Naive baseline | 13 | 27 | 21.00 |
| V1 | B0 | Table serialization | 18 | 32 | 30.67 |
| V3a | V1 | Query parsing | 18 | 33 | 41.00 |
| V3b | V3a | Issuer filtering | 25 | 39 | 44.63 |
| V4 | V3b | Document-type preference | 26 | 41 | 46.11 |
| V5 | V4 | Evidence-year matching | 32 | 45 | 52.34 |
| V6 | V5 | Two-issuer allocation | 32 | 46 | 52.67 |
| V7 | V6 | Retrieval abstention | 32 | 46 | 57.67 |
| V8 | V7 | Metric and table-row preference | 38 | 52 | 64.56 |

**Separate chunking experiment.** V2 branches from V1. Subsequent main-chain experiments resume from V1.

| Version | Parent | Change | Recall@5 / 46 | Correct / 60 | Score / 75 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V2 | V1 | Section-aware chunking | 14 | 27 | 29.00 |

**Task scores**

| Version | 1.1 / 8 | 1.2 / 7 | 2.1 / 5 | 2.2 / 10 | 2.3 / 15 | 3 / 10 | 4 / 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0 | 7 | 5 | 0 | 0 | 0 | 9 |
| V1 | 8 | 7 | 5 | 0 | 0 | 0 | 10.67 |
| V3a | 8 | 7 | 5 | 10 | 0 | 0 | 11 |
| V3b | 8 | 7 | 5 | 10 | 1.63 | 0 | 13 |
| V4 | 8 | 7 | 5 | 10 | 2.45 | 0 | 13.67 |
| V5 | 8 | 7 | 5 | 10 | 7.34 | 0 | 15 |
| V6 | 8 | 7 | 5 | 10 | 7.34 | 0 | 15.33 |
| V7 | 8 | 7 | 5 | 10 | 7.34 | 5 | 15.33 |
| V8 | 8 | 7 | 5 | 10 | 12.23 | 5 | 17.33 |
| V2 | 8 | 7 | 5 | 0 | 0 | 0 | 9 |

**Retrieval decisions and execution cost.** Kept is the number of answerable questions with passages. Rejected is the number of unanswerable questions with empty retrieval. All ten runs used zero student-side LLM calls.

| Version | Kept / 46 | Rejected / 14 | Calls | Input tokens | Output tokens | Est. USD | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 46 | 0 | 60 | 110,968 | 180 | 0.0168 | 7.409 |
| V1 | 46 | 0 | 60 | 114,222 | 184 | 0.0172 | 7.316 |
| V3a | 46 | 0 | 60 | 114,222 | 182 | 0.0172 | 7.815 |
| V3b | 46 | 0 | 60 | 108,042 | 187 | 0.0163 | 6.939 |
| V4 | 46 | 0 | 60 | 107,570 | 186 | 0.0162 | 8.215 |
| V5 | 46 | 0 | 60 | 110,857 | 193 | 0.0167 | 8.345 |
| V6 | 46 | 0 | 60 | 112,465 | 193 | 0.0170 | 8.540 |
| V7 | 46 | 7 | 53 | 97,633 | 170 | 0.0147 | 7.855 |
| V8 | 46 | 7 | 53 | 100,635 | 176 | 0.0152 | 8.588 |
| V2 | 46 | 0 | 60 | 63,573 | 180 | 0.0096 | 7.246 |

The archived results contain every prediction. The score file also gives category counts, parsing accuracy, chunk counts and test counts. [Formal results by version](experiments/submission/evidence) · [Machine-readable comparison](experiments/submission/official_scores.csv)

#### What changed between runs

- **B0 → V1.** B0 applies BeautifulSoup's default `get_text()` to the whole document, then uses the recursive splitter and whitespace-tokenized BM25 over all chunks. It has no parser or abstention decision. Restoring table structure made the required printed evidence identifiable somewhere in the corpus for all 21 questions where B0 lacked a complete match. Five of those questions gained a complete top-five hit. All 193 public scoring cells passed.
- **V1 → V2.** Section-aware splitting fixed 54 reported row/caption co-location gaps. It also increased the number of chunks from 330 to 905 under an unchanged five-passage budget. Seven old hits were lost and three gained. The net loss of four motivated retaining V1 as the parent of V3a. [Chunking analysis](experiments/V2.md)
- **V1 → V3a → V3b.** Parsing earned 10/10 before its output was used for retrieval. V1 and V3a had identical passages in all 300 positions and identical prompts on all 60 questions. The additional correct answer in V3a is generation variability. Activating issuer filtering in V3b reduced wrong-subject passages from 89/230 answerable retrieval positions to 0/230, and recovered five table questions and two comparisons. This gain depends on where the evidence is filed. [Issuer and parser analysis](experiments/V3.md)
- **V3b → V4 → V5.** Type preference recovered one complete hit while pushing one legitimate research passage for q004 from third to sixth. Year matching then preserved all 26 V4 hits and recovered three table questions and three comparisons. For q055, the FY2023 closing cash evidence rose from sixth to second. [Document type](experiments/V4.md) · [Evidence year](experiments/V5.md)
- **V5 → V6.** All 12 public comparisons received passages from both companies. Covered fact groups rose from 16/24 to 18/24, but complete comparison hits stayed at 7/12. The allocation recovered q004 and lost q017, where a necessary asset figure was fourth within its own company. The net gain of one correct answer therefore cannot be read as a recall gain. [Allocation analysis](experiments/V6.md)
- **V6 → V7.** The gate rejected five absent-subject questions and two missing-period questions, kept all 46 answerable questions and saved seven calls. All four undisclosed-metric questions remained open. Task 3 rose by five points. The other 53 prompts were unchanged. [Abstention analysis](experiments/V7.md)
- **V7 → V8.** Row relevance retained all 32 previous hits and recovered four table questions and two comparisons. All six also changed from wrong to correct. The first offline implementation scored **37/46**. After observing that result, an inspection found that a group heading immediately before the first data row cleared an established table header. A synthetic case reproduced the defect. The fix kept the same 1/4 weight and yielded **38/46** offline. Only the corrected version was run with the real generator. [Development snapshots and summaries](experiments/submission/development) · [Row-level analysis](experiments/V8.md)

### Error analysis

**An answer can be right with incomplete evidence, or wrong with complete evidence.** In B0, adjacent year values ran together in q013, so the scorer could not identify both printed net-profit figures as independent numbers. The generator nevertheless named the correct company. In V8, q023 likewise received the correct company name with only one of two cash figures retrieved. Conversely, V8 retrieved the printed FY2026 guidance of 8.5% for q008 and the generator returned `NOT_FOUND`. Among the 46 answerable V8 questions, 37 had both a complete evidence hit and a correct answer, one had a hit and a wrong answer, one had a miss and a correct answer, and seven had neither. [B0 records](experiments/submission/evidence/B0/results.csv) · [V8 records](experiments/submission/evidence/V8/results.csv)

**A year can belong to the wrong measure.** In q036 a sentence in the FY2025 report gave operating profit of 280.5 alongside a prior-year operating *margin* of 20.4%. The V5 prose feature rewarded the sentence for the FY2024 profit question. The correct FY2024 amount of 236.6 fell one place but remained in the top five. This error is visible in the ranks even though the answer passed. [Year-feature analysis](experiments/V5.md)

**Recognizing the right line can still leave it outside the context.** For q040 and q054, the inventory amounts rose from rank 14 to ranks 7 and 9. Inventory-risk prose competed for the same vocabulary. For q016, the gross-profit amount rose from rank 12 to 9 while revenue and margin passages remained competitive. The V7 and V8 generator prompts on q016 were identical and produced different wrong values. V8's public answers were correct on 10/12 fact, 18/22 table, 10/12 comparison and 14/14 unanswerable questions. The retriever itself rejected only seven of the latter. [Parent misses and revised ranks](experiments/submission/evidence/V8/parent_misses.csv)

### Generalization and limitations

A **synthetic generalization stress test** used 16 newly written reports and 60 questions about fictional issuers. Questions, expected fields, fact groups and source/value alternatives were frozen before V8 processed them. The scenarios deliberately targeted suspected failure modes. The instructor's private set was unavailable, and these proportions should not be extrapolated to it.

| Measure | Frozen synthetic result |
|---|---:|
| Complete facts present somewhere in the chunks | 47/47 answerable |
| Complete Recall@5 | **33/47 (70.21%)** |
| Fact / table / comparison recall | 4/6 · 27/35 · 2/6 |
| Correct company / year / document type | 57/60 · 60/60 · 60/60 |
| Answerable kept / unanswerable rejected | 47/47 · 4/13 |
| Serialized scoring cells / documents passing chunk checks | 374/375 · 16/16 |
| Maximum chunk length | 1,499 characters |
| Real model calls / end-to-end answer accuracy | 0 / unmeasured |

Four counterexamples qualify the public results. First, the known subject in S43 had a capacity figure reported only in another issuer's peer table. Filtering removed its only legal source. Second, a cents-per-share cell received an operating-profit amount bonus in S46. A separate probe rewarded a quarter's amount as annual. Third, an isolated report with a fiscal year written in words contained the requested amount, yet the gate returned an empty list. The 47/47 kept result applies to the main synthetic set only. Fourth, in a controlled comparison requiring four components from one issuer and one aggregate from the other, the score-ranked top five covered all five facts. Reserving the second seat for the other issuer reduced coverage to four. Given the reuse of public questions during development and these reproducible limitations, V8 was frozen for submission. [Frozen inputs](experiments/generalization/fixture) · [Observed diagnostic results](experiments/generalization/observed)

### Reproducibility

Run from the repository root. The experiments used Python 3.12.10. The constraints file records the observed package versions for repeatable installation.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt -c experiments/B0-constraints.txt
python -m pip check
```

**Offline, no key required.** The first command rebuilds all ten snapshots, reproduces their ordered retrieval results and independently grades the 600 archived real predictions. The next two demonstrate a single offline evaluation and reconstruction of a standalone variant. Supply a new destination for each run.

```sh
python experiments/submission/verify_scores.py runs/review
python run_ablation.py --version V8 --output-dir runs/offline-V8
python run_ablation.py --version V2 --materialize runs/rebuild/V2.py
PYTHON_DOTENV_DISABLED=1 HW4_REHEARSAL_VERSION=V8 python -m unittest discover -v
python experiments/generalization/stress.py hw4.py runs/stress
python experiments/generalization/mechanism_checks.py hw4.py runs/stress
```

The 124 historical tests include simulated concurrent generator responses. The synthetic stress test evaluates retrieval and never generates answers. More detailed comparisons can be rebuilt from the original stage-specific analysis scripts in a fresh directory. [Evidence provenance and diagnostic replay](experiments/submission/README.md)

**Real generation, billable.** For a deliberate live run, create a private, Git-ignored `.env` in the repository root and set `DEEPSEEK_API_KEY` in a local editor. Keep the key out of code, terminal history and logs. The command below creates a new output directory and calls the original teacher Runner. A repeat requires a new directory. The teacher supplies the grading key.

```sh
mkdir -p runs && mkdir runs/paid-V8 && python hw4.py --data-folder public_test --output runs/paid-V8/results.csv
```

A fresh run rebuilds the index. Reproducing the retrieval order is deterministic. A new paid generation can change answers even for identical prompts. The frozen full-source SHA-256 is `46bfb286cecf39237648e89ae1cb571ba4441af9a6db04ced524ea696e23d5b9`. [Version fingerprints](experiments/submission/provenance.json)

## Task 6: Personal Reflection — Who Am I in the Age of AI Agents?

### 1. What kind of person would you want to be in that world?

I would like to become a financially independent, intellectually curious, and responsible person who uses AI as a tool rather than allowing it to control my life.

I hope to have the freedom to pursue meaningful opportunities, explore different cultures, spend time with my family, and enjoy life without being constantly worried about money or work. More importantly, I want to maintain my ability to think independently and make decisions based on my own values.

Even if AI becomes more intelligent and capable than humans in many areas, I still want to take responsibility for my choices and remain in control of the direction of my life.

### 2. Which of your current ambitions would still matter?

My ambitions of achieving financial independence, building a successful career, and potentially starting my own business would still matter.

However, the meaning of success may change. If AI significantly reduces the effort required to complete professional tasks, simply being efficient or technically capable may no longer be enough to distinguish one person from another.

I would focus more on identifying meaningful business opportunities, understanding what people genuinely need, and creating sustainable value. Financial success would remain important to me, but mainly because it would provide greater freedom, security, and the ability to support the people I care about.

### 3. What would you want to be known for beyond your productivity and professional achievements?

Beyond my professional achievements, I would like to be known as someone who is trustworthy, generous, responsible, and willing to help others.

I hope my family and friends will remember me as someone who genuinely cares about them, keeps promises, and is present during important moments in their lives.

Professional success and wealth can be measured through numbers, but the quality of human relationships cannot be measured in the same way. I believe being respected and loved for my character would ultimately be more meaningful than being recognised only for my achievements.

### 4. What are you willing to struggle for, even when an AI agent could make the struggle unnecessary?

I would still be willing to struggle for personal growth, meaningful relationships, and goals that require courage, discipline, and commitment.

For example, AI can help me learn a new subject, develop a business idea, or solve a technical problem. However, if I completely avoid the learning process, I may lose the opportunity to develop my own understanding and judgment.

During this homework, I realised that receiving an AI-generated solution is not the same as understanding whether that solution is reliable. Some experimental changes improved performance, while others made it worse. This demonstrated the importance of questioning assumptions, evaluating evidence, and learning from failure.

I believe certain struggles are valuable not because they are necessary for producing an outcome, but because they shape the person who experiences them.

### 5. What skills, qualities, or experiences would still make you valuable?

I believe critical thinking, emotional intelligence, adaptability, creativity, communication, and ethical judgment will remain valuable.

AI may provide information and recommend decisions, but humans must still decide which objectives are worth pursuing and take responsibility for the consequences.

As a student interested in financial technology, I also believe that understanding business needs, evaluating risks, identifying opportunities, and building trust will continue to be important. Technical knowledge may become more accessible, but the ability to apply it responsibly in complex real-world situations will remain valuable.

Experiences such as working with different people, adapting to unfamiliar environments, and learning from mistakes can also help develop perspectives that cannot be obtained simply by asking an AI agent for answers.

### 6. If your value is no longer determined primarily by what you can do, how will you define who you are?

I would define myself through my values, choices, relationships, and the responsibilities I am willing to accept.

My identity should not depend entirely on my academic qualifications, professional position, income, or productivity. These achievements are important, but they represent only part of who I am.

Even if AI can perform many tasks better than I can, it cannot live my life on my behalf. My experiences, emotions, personal relationships, and decisions remain my own.

Ultimately, I would measure my life not only by what I achieve, but also by how I treat others, whether I remain true to my principles, and whether I live a life that I personally consider meaningful.

### 7. What should you start doing differently tomorrow?

Starting tomorrow, I should use AI more deliberately rather than relying on it simply for convenience.

Instead of accepting AI-generated answers immediately, I should question their assumptions, verify important information, and understand the reasoning behind the results. I should also invest more time in developing independent judgment, communication skills, and emotional intelligence.

Outside my academic and professional life, I should spend more meaningful time with my family and friends, explore new experiences, and pay greater attention to my physical and mental well-being.

The development of AI should not become an excuse to stop learning or avoid responsibility. Instead, it should give me more opportunities to learn, create, and pursue the things that genuinely matter to me.

In conclusion, I do not want my future to be defined by competition with AI. I want to use AI to expand my opportunities while preserving my independence, humanity, and sense of purpose. The ultimate goal of technological progress should not simply be to make people more productive, but to help them live more meaningful and fulfilling lives.
