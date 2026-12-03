# Assignment 6 and hardware testing handoff

**Team** Zoey Mo (zm73, GitHub `CMDHL`) and Huaijin Hu (hh833, GitHub
`HuaijinPeter`). Professor Heim approved the switch from walk-to-crouch
transitions to beat-synchronized squatting on a standing Go2.

## Branch and deliverables

- Review [dev](https://github.com/HuaijinPeter/BigRedGym/tree/dev).
  It starts from `origin/feature/ikpd-baseline` at `1885eb6`, which contains
  `origin/feature/rhythm-squat` at `2b176a9`, and incorporates upstream
  `main` at `50b6c61` with the course wireless deployment stack.
  `origin/main` at `5dca96b` retains the earlier walk-to-crouch submission.
- The [team script](../go2_deploy/custom_implementation/zm73_hh833.py)
  provides both stance-v6 PPO configs. The [hardware notes](go2rhythm-hardware.md)
  give checkpoint paths, observation layout, action scaling, PD settings,
  the command schedule and the offline bundle commands. Both `model_1000.pt`
  checkpoints exported to TorchScript on CPU from their saved run snapshots.
  Both passed the observation, actor output and joint-target comparison
  against MuJoCo at 50 Hz. The hardware notes record the results.
- The [one-page proposal PDF](rhythm_squatting_proposal_v13.pdf) was rendered
  from the checked-in [v13 Markdown](rhythm_squatting_proposal_v13.md).
  The [simulation archive](results/go2rhythm/README.md) includes the readiness
  evidence, and the [stance-v6 release](https://github.com/HuaijinPeter/BigRedGym/releases/tag/go2rhythm-stance_v6)
  contains a simulation screen recording and the checkpoints.
- The [draft PR body, old-PR comment and EdStem text](assignment-6-rhythm-draft.md)
  are ready for the new draft URL. The original draft is
  [LampLighterLab/BigRedGym #23](https://github.com/LampLighterLab/BigRedGym/pull/23),
  from `CMDHL:assignment-6-training-free-composition` to upstream `main`.

## Course requirements and readiness

[Assignment 6](https://github.com/LampLighterLab/MAE5110CodeAssignments/blob/main/assignments/assignment_6.md)
requires a proposal PDF up to two pages with testable outcome criteria,
separate simulation/hardware and sim-to-real assessments, a Draft PR to
upstream BigRedGym, and an EdStem post with the report, work-in-progress
screen recording, PR link and readiness evaluation. Notify staff for review.
Hardware booking requires at least 72 hours' notice, both full names and
NetIDs, the dev URL, checkpoint and implementation notes, and a group-named
Python file using the [current CustomConfig template](https://github.com/LampLighterLab/BigRedGym/blob/go2-wireless-deployment/go2_deploy/custom_implementation/go2trot_base.py).

The released C and B′+adv policies passed the simulation joint sync/safety
screen in all 60 trials per readiness cell at 0.75, 1.0 and 1.25 Hz and at
2 and 3 cm. The simulation results reflect one training seed per policy.
The first deployment profile is a 0.75 Hz, 1 cm supervised suspended trial.
Physical validation, actual motor limits and timing, and staff approval
remain pending. Later tempo changes and music playback need their own
approved deployment profile. The IK/PD baseline remains in simulation.

## Publication review

The private repository's branch and tag history was searched with
Gitleaks 8.30.1. The existing 15 release assets were matched to GitHub's
SHA-256 digests, and release archives and the 20 existing Actions log
archives were scanned. No credential signatures were reported. The tracked
`.env.vsim` file contains relative configuration paths. A historical W&B
config contains an entity and project name.

Historical project commits and three checkpoint archives
(`go2rhythm_stance_v6.zip`, `go2height_height_v1.zip`,
and `go2trot_trot_v1.zip`) include absolute local paths. The owner should
review those paths and contributor metadata before publication, including
history on `main`, the feature branches and tags. Current `dev` files use
relative or home-relative paths. Zoey has three local replacement ZIPs that
remove personal paths and preserve checkpoint bytes. Prior Actions logs also
become visible when the repository goes public. Raw audit files are local
and excluded from the branch. The current branch has no training logs,
generated policy bundles or raw private audit reports.

## Owner actions

1. Complete the publication review above, then make
   `HuaijinPeter/BigRedGym` public. The current account has push access
   and lacks repository admin access. See [GitHub's visibility guide](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/managing-repository-settings/setting-repository-visibility).
2. Open a **Draft** PR to `LampLighterLab/BigRedGym:main` using the prepared
   body. GitHub reports the development repository as a standalone
   repository. Use a fork in upstream's network for the PR head. Huaijin
   can push the approved `dev` commit to a different-named public fork,
   or coordinate with Zoey to push it to the existing verified upstream
   fork `CMDHL/BigRedGym` as a new branch such as `assignment-6-rhythm-squat`.
   See [GitHub's PR-from-fork guide](https://docs.github.com/en/pull-requests/how-tos/create-pull-requests/creating-a-pull-request-from-a-fork).
3. Add the new PR URL to the comment draft and post it under
   [the original PR](https://github.com/LampLighterLab/BigRedGym/pull/23).
   Confirm that both PRs link to each other.
4. Post or update the [EdStem project discussion](https://edstem.org/us/courses/103446/discussion)
   with the proposal and simulation recording, the readiness findings and
   the new Draft PR link. Notify course staff and book the supervised test
   at least 72 hours ahead once staff can review the branch and checkpoint.
