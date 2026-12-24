# Vietnamese spam data

This folder holds no data. `prepare_vi.py` (in `data/utils/`) builds `data/clean_vi/` from files that you download
yourself; put them in `data/vietnamese/raw/` (ignored by git) and describe them in `sources.json`
(start from `sources.example.json`).

What is known about the three data sets found in the literature, checked on 2026-12-24 from the papers and the pages
that host them:

| Source | Content | Size | Availability and licence |
|---|---|---|---|
| Vietnamese SMS corpus (Pham and Le-Hong, IALP 2016, arXiv 1705.04003) | SMS from the operators Viettel and Vinaphone, labelled by hand | 6,599 messages: 5,557 legitimate, 1,042 spam. About 70% of the spam comes from the operators and carries tags such as [QC...] or [TB...] | The paper says the data is available for research and names the first author's GitHub profile (github.com/pth1993), not a repository. No licence is stated. |
| VNSED (Nguyen and Ngo, Journal of Computer Science and Cybernetics, 2026) | Vietnamese emails | 6,008 emails: 3,368 ham, 2,640 spam | The paper gives no download link and no licence. Ask the authors. |
| ViSpamReviews (Van Dinh, Luu and Nguyen, 2022, arXiv 2207.14636) | Product reviews from Vietnamese e-commerce sites. **Not SMS.** | 19,868 reviews collected (the paper's figure) | On the Hugging Face Hub as `visolex/ViSpamReviews` (one CSV of 3.76 MB). The page of the file shows no licence. |

Things to keep in mind:

- Three different kinds of text. A model trained on reviews learns review spam, so the Vietnamese results are reported
  per source and are not an SMS result unless the SMS corpus is part of the run. Leave-one-source-out needs at
  least two sources.
- The operator spam of the SMS corpus is easy to find by its tags (the paper uses the tags alone as a baseline).
  `carrier_regex` in the config marks those messages, and `train_vi.py` reports the rest of the SMS data separately,
  together with a "tag means spam" rule for comparison.
- Every source needs a `name` of its own. It becomes a row of the report, and `all` is taken: it is the row of the
  whole test set (`prepare_vi.py` refuses a source with that name, or two sources with the same name).
- `carrier_regex` is run by Python's `re`, which has no time limit. Keep the pattern simple: one with nested repeats
  such as `(a+)+` can run for hours on a long message. The config is trusted like code; a pattern that does not
  compile stops the run and names its source.
- A message that starts with `=`, `+`, `-` or `@` is written to the CSV files with a `'` in front, because a
  spreadsheet that opens the file would run it as a formula; `train_vi.py` takes the `'` off again (`stats.json` says
  `"formula_escaped": true`). The files hold such a message with the `'` in front, whatever a spreadsheet shows.
- A (source, label) group of 3 or more messages puts at least one message into validation and one into test, however
  small the group is (a group of 2 puts one into test, a single message stays in train).
- `stats.json` is written last and holds the SHA-256 of the three files. `train_vi.py` refuses a folder in which they
  do not match, which means that a preparation was stopped half way or two preparations wrote into the same folder.
  Run `prepare_vi.py` again, and do not run two at once on one `--out`.
- PhoBERT needs word segmentation by VnCoreNLP: Java and the package `py_vncorenlp` (`pip install py_vncorenlp`),
  which is not in `requirements.txt` because XLM-R does not use it.
- Check the terms of use of every source before you train on it or publish a model trained on it. Neither the SMS
  corpus, VNSED nor ViSpamReviews states a licence on the pages above.
