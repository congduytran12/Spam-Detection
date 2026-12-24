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
- Check the terms of use of every source before you train on it or publish a model trained on it. Neither the SMS
  corpus, VNSED nor ViSpamReviews states a licence on the pages above.
