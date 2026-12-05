# Go2 rhythm squat deployment for B′+adv

Deploy `go2rhythm_reactive` with `Go2RhythmReactiveDeploy` from
`go2_deploy/custom_implementation/zm73_hh833.py`. 43 inputs include the height target sampled 13 ms ahead of the beat clock.
The training checkpoint is `model_1000.pt` (iteration 1,000).

Download and extract the original checkpoint with its saved training config.
On a supported machine with the course environment, export it from the
repository root:

\`\`\`bash
gh release download go2rhythm-stance_v6 -R HuaijinPeter/BigRedGym -p go2rhythm_stance_v6.zip
unzip -q go2rhythm_stance_v6.zip
uv run --frozen python -m scripts.export_go2_policy --task go2rhythm_reactive \
  --run_name Nov23_15-52-59_stance_v6 --name stance_v6_Bprime
\`\`\`

The output is `logs/policies/stance_v6_Bprime/`. Each output is one of 12 joint
position residuals, scaled by `[0.2, 0.3, 0.3] × 4` rad and added to
`[0, 0.9494, -1.8988] × 4` rad in FL, FR, RL, RR order before mapping to
Unitree motors. Control runs at 50 Hz with gains 20/0.5, zero feed-forward
torque and no action EMA. Joystick velocity commands do not enter the policy.
The standard RC controls apply, including **A** for custom control and
**X** for e-stop.

See the [team H4 runbook](https://github.com/HuaijinPeter/BigRedGym/blob/dev/docs/go2rhythm-hardware.md#h4-in-upson-522)
for the matched C and B′+adv session, conductor settings, and log recovery.
The [original booking branch URL](https://github.com/HuaijinPeter/BigRedGym/tree/dev)
points to the team checkout with both policies.
