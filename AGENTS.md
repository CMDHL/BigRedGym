# MAE 5110 rhythm squat project

This project compares stationary, beat-synchronized Unitree Go2 squats using
a rule-based IK/PD baseline, the reactive PPO policy B′, and the phase-conditioned
PPO policy C. This branch owns the IK/PD controller, its evaluation and recording
integration, and comparison diagnostics. Huaijin owns the PPO training work.
Follow the repository conventions in [the Q2 developer guide](genAI_skills/AGENTS.md).

## Git workflow

- Work on `feature/ikpd-baseline`. Preserve other contributors' edits and stage
  only files that belong to the change.
- Use `origin` at the private `HuaijinPeter/BigRedGym` repository for project
  collaboration. Verify the current branch and `git remote get-url --push origin`
  before publishing.
- Archive project experiment data, statistics, plots and reports with each handoff.
  Keep working outputs under `logs/`. Commit compact results under
  `docs/results/go2rhythm/` and share larger evidence and selected recordings
  via the private repository's Releases. Record existing release links and the
  paths and reasons for local-only files. Follow the
  [results workflow](docs/results/go2rhythm/README.md).
- Test, commit, and push meaningful progress proactively without waiting for a
  separate request. Use `git push origin HEAD:refs/heads/feature/ikpd-baseline`.
- When relevant, fetch `origin/feature/rhythm-squat` and inspect Huaijin's changes.
  Get approval before any merge or push to another branch.
- Keep the [evaluation handoff](docs/ikpd-baseline-handoff.md) current with verified
  results, open issues, and decisions as the project progresses.
