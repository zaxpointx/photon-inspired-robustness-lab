# What we don't have, and how to get it

Written 2026-12-05. Everything an agent could build from public information is in the repo. What's left needs hardware, people, or access that only someone else can give. This page lists each gap, who can close it, and the realistic way to do it. Facts about outside programs are from public pages and may have changed; check them before acting.

## Hardware

Photon runs on 1,920 GPUs of Frontier. We have one Mac and, soon, Byron's 16 GB card.

- **Byron's GPU (have it, not yet run).** Closes the most for the least: real throughput, the 1-to-8-worker scaling curve, bigger target models (7B to 14B) and a bigger judge. Tasks 11 to 15.
- **Two or three machines on one store (have them, not yet run).** The decentralized design, across real machines. Task 9.
- **A rented multi-GPU node for one planned run.** Cloud providers rent 8-GPU machines by the hour, at tens of dollars an hour. Worth it only for one question: does the scaling curve stay straight past 8 workers? Plan the run on Byron's card first so the rented hours aren't spent debugging. Needs Cayden's decision, since it costs money.
- **Free research compute.** In the US, NSF ACCESS and the National AI Research Resource pilot give compute to researchers and educators. Both expect a project lead at a school or research institution, so a student would apply through a teacher or professor. A small allocation would cover the scaling test.
- **Frontier itself.** Time on ORNL's machines goes through formal allocation programs for established researchers. Not a realistic direct path. The realistic one is working with ORNL people (below).

## ORNL's own pieces

The judge, the scoring, the attack catalog and the tuning Photon uses are not public (docs/COMPARABLE_SYSTEMS.md). Nobody outside ORNL can copy them. Three ways to learn more:

- **Watch for a paper.** OSTI (osti.gov) and arXiv are where an ORNL technical report or paper would appear. Search for Photon, Begoli and Hutchins every few weeks.
- **Ask.** CAISER at ORNL built Photon. A short, honest email works best: we built an open version from your public description, here's the repo and what we learned, would you be willing to answer two questions. Don't describe it as a copy or claim any connection.
- **Student programs.** ORNL is in Tennessee and runs student research programs listed on its education pages. Check which ones take high school students and their deadlines. This is the only path to working on how they actually run it.

## People

- **Hand labels.** The judge panel showed the judging rule moves the headline rate from 2% to 58% on the same answers. 200+ labels from Cayden and Jacob, marked without seeing the judge's verdict, settle which rule to trust. Task 10. Nothing else improves the numbers as much.
- **A security reviewer.** Byron's read of the security section (task 16). An outside reviewer from a school or a local security meetup would add a second opinion.

## Things we chose not to have

- **The attack search.** An optimizer that writes or tunes jailbreak prompts. Not built, and Claude-based agents will decline it (docs/ADVERSARIAL.md, "Not built"). Legitimate work of that kind happens inside organizations doing authorized red-teaming, which is another reason the ORNL path matters.
- **Closed models behind an API.** The lab tests only models running on our own machines. That's a safety rule (SAFETY.md), not a gap.

## What the settings search and the security catalog changed

Before this round, the adversarial side could only replay a fixed catalog. Now `prlab adversarial sweep` runs Photon's loop on it, seed with published attacks, search, stop when nothing worse turns up, confirm on held-out cases, over the knobs a deployer controls (docs/ADVERSARIAL.md, "Settings search"). `data/security_catalog.yaml` maps every OWASP LLM Top 10 entry, the matching MITRE ATLAS techniques and NIST AI 600-1 risks to public test sets and to what the lab covers. Since then the agent harness (`prlab agent run`) and the insecure-code scorer closed the two biggest holes the catalog showed. What an agent can still do is tasks 21 to 23 in docs/TASKS.md.
