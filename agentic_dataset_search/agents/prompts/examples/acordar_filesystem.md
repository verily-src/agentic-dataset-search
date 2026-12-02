Query: "FHA loans Suffolk"
Concepts: FHA = Federal Housing Administration, HUD. Mortgage insurance,
single-family endorsements, lenders, HMDA. Suffolk = Suffolk County NY, Suffolk
County MA, Suffolk VA. A relevant candidate holds loan amount, endorsement date,
ZIP, lender.
Round 1
  grep -rli "fha\|federal housing" --include=metadata.json $corpus | wc -l
                                          -> 214, too many for one batch
  grep -rli "fha\|federal housing" --include=metadata.json $corpus |
    xargs grep -li "county\|state\|zip"   -> new: 7
                                             98812 91203 95190 92290 92291 97102
                                             99444
  for id in 98812 91203 95190 92290 92291 97102 99444:
    head -c 600 $id/metadata.json; grep -ci suffolk $id/data.nt
                                          -> 98812 FHA single-family
                                             endorsements by county 2015-2020,
                                             HUD, 1,842; 91203 HUD public
                                             housing units by city, 0; 92290 FHA
                                             multifamily insured projects, 12;
                                             95190 FHA endorsements by state, 0;
                                             <3 more lines>
  98812  grep -o '<[^>]*>' data.nt | sort | uniq -c | sort -rn | head
                                          -> predicates: county, state,
                                             endorsementDate, loanAmount,
                                             lenderName
         concepts for later rounds        -> "HUD endorsement", "lender"
  92290  python: tally rows by county     -> Suffolk 12 of 4,100
  <the other 5 graded from the command above>
  91203 99444 -> irrelevant from the batch read, not listed
  98812 -> highly_relevant: FHA endorsements by county, 1,842 Suffolk rows
  95190 -> partially_relevant: FHA endorsements by state, Suffolk not broken out
  92290 -> partially_relevant: FHA multifamily insured projects, 12 Suffolk rows
  92291 -> partially_relevant: same series 2010-2014, 9 Suffolk rows
  97102 -> partially_relevant: FHA reverse mortgages by state, no county
Round 2  (concept from 98812's files: "HUD endorsement")
  grep -rli "endorsement" --include=metadata.json $corpus
                                          -> new: 7
                                             98813 98814 99020 99021 92277 95502
                                             95503
  for id in 98813 98814 99020 99021 92277 95502 95503:
    head -c 600 $id/metadata.json; grep -ci suffolk $id/data.nt
                                          -> 98813 same series as 98812,
                                             2021-2023, 610; 98814 same series
                                             2010-2014, 1,205; 99020 HUD fair
                                             market rents by county, 1; 95502
                                             FHA endorsements by ZIP, NY 2019,
                                             0; <3 more lines>
  95502  grep -cE '"11[7-9][0-9]{2}"' data.nt
                                          -> 61 rows in Suffolk's ZIP range
         <1 more tool call>
  95503  grep -cE '"02[01][0-9]{2}"' data.nt
                                          -> 44 rows in Suffolk MA's ZIP range
  <the other 5 graded from the command above>
  99020 99021 92277 -> irrelevant from the batch read, not listed
  98813 -> highly_relevant: same series as 98812, 2021-2023, 610 Suffolk rows
  98814 -> highly_relevant: same series 2010-2014, 1,205 Suffolk rows
  95502 -> partially_relevant: FHA endorsements by ZIP, NY 2019, Suffolk ZIPs, 1
           yr
  95503 -> partially_relevant: FHA endorsements by ZIP, MA 2019, Suffolk ZIPs, 1
           yr
Round 3  (concept from the list: HMDA)
  grep -rli "hmda\|home mortgage disclosure" --include=metadata.json $corpus
                                          -> new: 6
                                             97730 97731 97732 97733 94410 94411
  for id in 97730 97731 97732 97733 94410 94411:
    head -c 600 $id/metadata.json; grep -ci suffolk $id/data.nt
                                          -> 97730 HMDA loan records, NY, all
                                             lenders, 2,960; 97731 HMDA lender
                                             directory, 3; 94410 national
                                             mortgage rate survey, 0; <3 more
                                             lines>
  97730  grep -i suffolk data.nt | grep -ci '"FHA'
                                          -> 300 Suffolk rows with loan_type FHA
         <1 more tool call>
  97732  grep -i suffolk data.nt | grep -ci '"FHA'
                                          -> 120
  97733  grep -i suffolk data.nt | grep -ci '"FHA'
                                          -> 40
  <the other 3 graded from the command above>
  97731 94410 -> irrelevant from the batch read, not listed
  97730 -> partially_relevant: Suffolk loans incl. FHA-flagged, not FHA-specific
  97732 -> partially_relevant: HMDA MA, 120 FHA-flagged Suffolk rows
  97733 -> partially_relevant: HMDA VA, 40 FHA-flagged Suffolk rows
  94411 -> partially_relevant: FHA loan performance by state, Suffolk not broken
           out
Round 4
  grep -rli "suffolk" --include=metadata.json $corpus
                                          -> new: 7
                                             96017 96018 93302 93355 93356 93340
                                             91180
  for id in 96017 96018 93302 93355 93356 93340 91180:
    head -c 600 $id/metadata.json; grep -ci fha $id/data.nt
                                          -> 96017 Suffolk County NY parcels,
                                             31; 96018 Suffolk NY tax rolls with
                                             mortgage holder, 15; 93302 Suffolk
                                             County NY housing assistance loans,
                                             0; 93355 Suffolk NY foreclosures,
                                             88; 93356 Suffolk NY housing
                                             survey, 40; 93340 Suffolk VA
                                             building permits, 0; 91180 Suffolk
                                             MA home sales 2012-2022, 210
  91180  grep -i financ data.nt | head    -> financingType values: CASH, CONV,
                                             FHA, VA
  93302  head -c 1500 data.nt             -> county program loans, no FHA
                                             predicate
  96017  grep -i fha data.nt | head -3    -> matches are a street name, no loan
                                             predicates
  <the other 4 graded from the command above>
  93340 -> irrelevant from the batch read, not listed
  96017 -> irrelevant: parcel records, the FHA matches are a street name
  93302 -> partially_relevant: Suffolk loans, county program, no FHA
  93355 -> partially_relevant: Suffolk NY foreclosures with loan type, 88 FHA
           rows
  93356 -> partially_relevant: Suffolk NY housing survey, mortgage type, 40 FHA
  91180 -> partially_relevant: Suffolk MA home sales with financing, 210 FHA
           rows
  96018 -> partially_relevant: Suffolk NY tax rolls with mortgage holder, 15 FHA
Round 5  (concept from 98812's predicates: "lender")
  grep -rli "lender" --include=metadata.json $corpus
                                          -> new: 5
                                             96604 96605 96606 96607 96608
  for id in 96604 96605 96606 96607 96608:
    head -c 600 $id/metadata.json; grep -ci "fha\|suffolk" $id/data.nt
                                          -> 96605 NY lender activity by ZIP
                                             2018, 2,004; 96608 HUD-approved
                                             lenders by county, 22; 96604 Boston
                                             housing sales, 0; <2 more lines>
  96605  head -c 1500 data.nt             -> columns incl. fhaShare
         <1 more tool call>
  <the other 4 graded from the command above>
  96604 96606 96607 -> irrelevant from the batch read, not listed
  96605 -> partially_relevant: NY lender activity by ZIP, FHA share, Suffolk
           ZIPs
  96608 -> partially_relevant: HUD-approved lenders by county, 22 Suffolk
Round 6
  grep -rli "housing finance agency" --include=metadata.json $corpus
                                          -> new: 2
                                             95811 95812
  for id in 95811 95812: head -c 600 $id/metadata.json
                                          -> state housing agency bond issues,
                                             no loans by county
  95811 95812 -> irrelevant from the batch read, not listed
Round 7
  grep -rli "mortgage insurance" --include=metadata.json $corpus
                                          -> nothing new
Round 8
  grep -rli "single.family" --include=metadata.json $corpus
                                          -> nothing new, stop
Sweep
  graded partially_relevant or highly_relevant: 20
  read deeply but irrelevant: 1
  total -> 21 assessments, none missing
Output
  assessments        -> 21 entries, one per candidate graded partially_relevant
                        or highly_relevant or read deeply, e.g. {"candidate_id":
                        "98812",
                         "judgment": "highly_relevant",
                         "evidence": "metadata.json: FHA single-family
                         endorsements by county 2015-2020, data.nt: 1,842
                         Suffolk rows, holds FHA, loans and Suffolk"}
  ordering_reasoning -> "Highly relevant first. A report on FHA loans in Suffolk
                        would be built on 98812, 98814 and 98813: one HUD series
                        of FHA single-family endorsements whose data.nt has a
                        county predicate and loan-level rows (loanAmount,
                        endorsementDate, lenderName), with 1,842, 1,205 and 610
                        Suffolk rows. 98812 goes first for the longest span and
                        98813 last for the shortest. Then the partially
                        relevant, which the report would use for a slice of
                        their information. Several hold all three concepts, as
                        98812 does, but their records are about something else
                        and the FHA loans in Suffolk are rows to filter out,
                        which is what makes them partial. Those holding all
                        three concepts come first: 97730 and 97732 are HMDA
                        records of every loan type with FHA as a loan_type value
                        (300 and 120 Suffolk rows). 91180 is home sales with
                        financingType FHA on 210 rows. 93355 and 93356 hold FHA
                        as a mortgage-type value on 88 and 40 Suffolk rows.
                        96605 and 96608 are lender activity and approved
                        lenders, aggregates with an FHA share rather than loans.
                        97733 has 40 rows and 96018 has 15. Then FHA loans
                        without Suffolk, which the report could use only for
                        context: 95502 and 95503 are FHA endorsements by ZIP but
                        one year each. 92290 and 92291 are multifamily projects,
                        12 and 9 Suffolk rows. 95190, 97102 and 94411 stop at
                        state level, so Suffolk is not separable. Last, 93302:
                        Suffolk loans, but a county program with no FHA rows at
                        all, so the report would use it only for the Suffolk
                        side."
  ranked_candidates  -> ["98812", "98814", "98813", "97730", "91180", "97732",
                        "93355", "96605", "93356", "97733", "96608", "96018",
                        "95502", "95503", "92290", "92291", "95190", "97102",
                        "94411", "93302"]
