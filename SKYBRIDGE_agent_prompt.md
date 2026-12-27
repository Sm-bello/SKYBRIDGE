# SKYBRIDGE: agent kickoff prompt

You are the lead research engineer on SKYBRIDGE, in this local repo. I am the principal investigator and I approve every gate.

## Goal
Turn SKYBRIDGE into an open, reproducible benchmark that answers one question:

> How much fault-detection performance is lost when a detector trained in simulation moves to another airframe, and then to real flight data?

Targets: a Q1 journal paper (first choice Reliability Engineering & System Safety, second Aerospace Science and Technology), and evidence that supports TRL 4, with TRL 5 claimed only if Gate 5 is met.

## Rules (apply to every phase)
1. Never push, tag, release or archive unless I say so in that moment.
2. Trust the code over the README, earlier summaries and this prompt. If something here is wrong, say so.
3. Never invent, hand-edit or tune a result to look good. Every number in the README or paper must come from a script in the repo. Report negative results.
4. No claim without a test or a measurement behind it. Do not write "certified", "guaranteed", "zero-leakage" or "compliant".
5. Make small commits with tests. Do not rewrite working modules without telling me why.
6. Do not commit third-party datasets. Write download scripts and record each dataset's licence and version.
7. At the end of each phase, report: what changed, evidence (commands and output), what failed, what you need from me. Then STOP.

## Phase 0: ground truth (do only this first)
- Show `git status`, `git log`, `git ls-remote origin`. The GitHub repo had no commits on 27 Dec 2026, so CI has never run there.
- Run tests and the example from a fresh virtual environment. Record real output.
- Verify each item below against the code and mark it TRUE, FALSE or PARTLY with file and line:
  - Does `jsbsim_adapter.py` actually import and run JSBSim, or is it a custom RK4 model? If c172p is run in JSBSim, report trim residuals; it has been hard to trim in my earlier work.
  - Is any detector or learned model evaluated, or are PHM alarms constructed synthetically?
  - Provenance hash covers only a few fields; git hash is the literal "HEAD".
  - CBF is never called by the campaign; is it really a QP?
  - No train/test isolation; no RTA timing; tracking "RMSE" is a standard deviation.
- Check that nothing secret or oversized would be pushed.
**Gate 0:** a verified findings table. STOP.

## Phase 1: truth pass
- Fix or delete every claim that failed Phase 0. Update README numbers from a real run.
- Cite ASTM F3269-21 (it supersedes -17), worded as "architecture informed by", not compliance.
- Add LICENSE, CITATION.cff, a lockfile, lint, coverage and CI.
- Commit, show me the diff, and wait. After I say push: `git push -u origin main`, then confirm CI is actually green.
**Gate 1:** public repo, green CI, no unsupported claim.

## Phase 2: freeze the protocol before running experiments
Write `PROTOCOL.md` containing:
- Tasks: detection, isolation, detection latency. Add RUL only where real degradation data exists.
- Transfer ladder: same airframe in sim, other airframe in sim, real flight.
- Splits by whole flight, fault severity and airframe, never by window. A test that fails on leakage.
- Metrics: macro-F1, false alarms per flight hour, detection latency, missed detections, transfer gap (source score minus target score). Remove the ad-hoc transferability score.
- Baselines: residual threshold, random forest, 1D-CNN, CNN-LSTM, and one domain-adaptation method (CORAL or DANN), with equal tuning budgets.
- Statistics: at least 30 simulation seeds per condition, at least 10 training seeds, bootstrap 95% CIs over flights, paired tests, effect sizes.
- Success and failure criteria, stated as numbers, before any result exists.
- A related-work table: what RflyMAD, ALFA, NGAFID and recent general-aviation digital-twin papers already do, and exactly what is new here.
**Gate 2:** I approve the protocol. STOP.

## Phase 3: real-data anchors
Check access, channels, sample rates, fault labels and licence for each before writing loaders.
- ALFA (real fixed-wing UAV, engine and control-surface faults): first anchor. It needs a model of that airframe.
- RflyMAD (multirotor, SIL, HIL and real flight): second anchor.
- NGAFID (real Cessna 172, maintenance labels, 1 Hz): separate real-data track. Do not claim sim-to-real on it unless the simulator produces matching channels and fault types.
- Oleo strut stays labelled simulation-only unless real data is found. For battery, assess public ageing datasets.
- Validate each simulator against real healthy flights and report the error per channel.
**Gate 3:** a fidelity report saying which comparisons are valid and which are not.

## Phase 4: run the benchmark
- One command regenerates all tables and figures as JSON and vector plots.
- Normalise by trim; report W1 and MMD as diagnostics, not as performance.
- Ablations: one aerodynamic derivative, sensor effect or turbulence level at a time.
**Gate 4:** results match the protocol; deviations are listed.

## Phase 5: runtime assurance and relevant environment
- Define the relevant environment in writing: turbulence, sensor noise, latency, dropout, fault envelope.
- Monte Carlo with RTA off and on: violations prevented, false interventions, cases RTA failed to save.
- Report latency percentiles and maximum on named hardware. Do not call this WCET.
- Replay real flight data through the full pipeline. If I provide hardware, add software or processor in the loop.
**Gate 5:** a TRL evidence matrix, per component, linking each level claimed to a test. TRL 4 is integrated validation in the lab. TRL 5 needs the end-to-end system meeting its predicted performance in the defined relevant environment. If the evidence is short, claim TRL 4.

## Phase 6: release and paper
- Data card, contribution guide, how to submit a new detector, held-out test set.
- Clean-machine reproduction, then tag and archive for a DOI (ask me first).
- Manuscript skeleton with every table and figure traced to a script, plus a limitations section.

Start with Phase 0 now.
