# Audit: day definition of daily gridded predictors in data-driven environmental models

Procedure as carried out (not a random sample):
- Candidates: four SciSpace searches (400 records, 249 after removing duplicates, reviews and
  preprint posts), eight Crossref title searches for ERA5/ERA5-Land/IMERG/reanalysis with a
  machine-learning term (92 journal articles after title filters), and two PubMed searches
  (55 records, 35 with a full text in PubMed Central, plus 4 found later).
- Screening by title and abstract, then the data and methods sections of every candidate whose full
  text could be opened (PubMed Central, Copernicus, Frontiers, MDPI, medRxiv) were read: 57 full texts.
  Paywalled journals and pages that the fetch service could not open were not read.
- One study (Mexico City PM2.5) was coded from a verbatim full-text sentence returned by the SciSpace
  extraction tool, not from a page read here.

Eligible: a data-driven model (machine learning, deep learning, or statistical) that uses a daily
gridded product (reanalysis or satellite) as input and a daily target observed or dated at local sites.
Not eligible: product evaluation, downscaling or bias correction of the product itself, targets that are
the same gridded product, monthly or coarser, sub-daily only, reviews, conceptual hydrological models.

Fields:
- products, daily_source (how daily values were made), region, utc_offset_h (standard time, east
  positive), max_east_offset_h (largest eastern offset in the study area, 0 for areas west of Greenwich)
- timing: same, lagged, both, unclear
- day_statement: explicit (time zone of the daily aggregation stated or alignment with local days
  described), partial (local time stated for the target only), none
- risk: lagged or both, max_east_offset_h >= 3, and day_statement not explicit

Result: 25 eligible studies.
