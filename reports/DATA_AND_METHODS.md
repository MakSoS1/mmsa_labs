# Dataset provenance and feature definitions

The supplied feature table contains 1,949 records. The original authors describe 929 human academic documents and 1,020 generated sections. Human excerpts were length-matched to generated texts according to `build_dataset.py`. The source JSONL files, document URLs, prompts, generation settings and exact model artifacts are not included. Those collection claims cannot be independently verified from this repository. Generator/source strings should be treated as supplied labels, not independently established model identities.

The committed CSV and split indices permit reproduction of the tabular analyses. Rebuilding the CSV additionally requires the five source files listed in `build_dataset.py`; run that script only if those inputs are available. Text extraction artifacts, source genres and generation prompts can be confounded with class. There is one supplied document ID per row; the repository does not establish whether source documents or prompts have additional relationships requiring grouped validation.

| Feature | Type | Definition from extraction code |
|---|---|---|
| mean_word_len | Continuous | Mean token length in characters |
| long_word_ratio | Continuous | Fraction of tokens with at least 10 characters |
| mean_sent_len | Continuous | Mean token count in detected sentences |
| sent_len_std | Continuous | Sample SD of sentence token counts; undefined with fewer than three sentences |
| ttr | Continuous | Unique lowercase tokens divided by total tokens |
| hapax_ratio | Continuous | Tokens occurring once, divided by total tokens |
| nominal_ratio | Continuous | Matches to the predefined nominal suffix expression per token |
| comma_rate | Continuous | Commas divided by token count |
| words_per_comma | Continuous | Token count divided by commas; undefined without commas |
| digit_ratio | Continuous | Digit characters divided by normalized text length |
| upper_ratio | Continuous | All Unicode uppercase characters divided by matched Cyrillic/Latin letters; values above one can reflect mismatched character definitions |
| cyrillic_ratio | Continuous | Cyrillic letters divided by matched Cyrillic/Latin letters; undefined when denominator is zero |
| char_entropy | Continuous | Shannon entropy in bits of lowercase normalized text characters |
| word_entropy | Continuous | Shannon entropy in bits of lowercase tokens |
| mean_paren_len | Continuous | Mean character length of matched parenthetical spans; undefined without eligible spans |
| sent_count | Discrete | Number of detected sentences of at least 15 characters |
| cliche_count | Discrete | Sum of predefined phrase/substring occurrence counts |
| enum_count | Discrete | Enumeration-expression matches |
| summary_count | Discrete | Summary-expression matches |
| specific_ref_count | Discrete | Matches to dates, article references, case numbers and related patterns |
| has_yo | Binary | Presence of Cyrillic yo character |
| has_quotes | Binary | Presence of opening guillemet or double quote |

`doc_id` and `source_model` are excluded from predictors. `is_ai` is the response. A parenthesis indicator, where included, is derived from missingness before imputation.

The revision retains the original test membership, selects candidates by five-fold training log-loss, refits preprocessing inside every fold, and reports paired exploratory test comparisons. The test set was already consulted in earlier development; it is not newly untouched. No independent confirmation or general-purpose authorship detection claim is made.

The two named authors are retained from the original submission. The revision was prepared with AI coding assistance. Specific human contributions and any course-required AI-use declaration should be confirmed by the authors rather than inferred from repository ownership.
