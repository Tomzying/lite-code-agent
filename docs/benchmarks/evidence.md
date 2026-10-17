# Historical benchmark evidence

These are historical local experiments, not official Aider leaderboard results or
validation of the current working tree. Original raw results remain locally in
`benchmark-results/`; curated metadata below is suitable for source control and
contains no raw trajectory, auth configuration or machine-specific output path.

## Exercism: ten-task comparison

[Summary and exclusions](results/exercism-10-historical.json) preserves the original
counts and cost/usage availability. litecode and Pi both completed ten tasks. In
this run Pi used less elapsed time and reported cost; budget enforcement was not
identical across external harnesses. See [the protocol](multi-harness.md).

The Aider run is **invalid for a coding comparison**: its harness log reports
`ModuleNotFoundError: No module named 'aider'`. Its 0/10 must not be used to claim
that litecode outperforms Aider. The original summary reported zero infrastructure
errors, which was incorrect for these startup failures. Current runner code
classifies nonzero harness exits as infrastructure errors; the curated historical
record marks the old result invalid without rewriting original artifacts.

Later litecode-only runs used different code/configurations. They are not new
contemporaneous measurements of Pi or Aider.

## Explicit Edit: fixed 24-task pilot

[Selection metadata](results/explicit-edit-24-manifest.json) records task IDs,
categories and fixture hashes from the original manifest. It is a compact view,
not a copy of task prompts or expected files. `selection_sha256` retains the
generator's original selection hash and is not the hash of this compact JSON.

[The historical summary](results/explicit-edit-24-historical.json) records the
configured model and common limits. The proxy run reported:

| Tool | Final file checks passed | First edit passed | Editing errors | Timed out |
| --- | ---: | ---: | ---: | ---: |
| apply_patch | 21/24 | 20/24 | 0 | 2 |
| apply_unified_diff | 19/24 | 16/24 | 8 | 6 |

File correctness and clean termination are separate: a timeout may coexist with
correct final files. This is one trial per task/tool, with interface and executor
measured together; it does not isolate executor quality or establish a stable
8.3-percentage-point expected gain. The configured proxy model name is not an
independent verification of its upstream model identity. Missing token usage is
unknown. Historical newline behavior differs from the current default, so a new
run is required before reporting these as current-version scores.

Earlier pilot and Qwen results remain diagnostic experiments. The first Qwen run
was incomplete (20 tasks per tool, no editing calls); Qwen v2 completed 24 tasks
per tool and reported 0/24 versus 1/24 with many edit failures. Neither is evidence
that a patch executor cannot apply a valid patch. Separate request/auth failures,
tool selection/arguments, patch parsing/matching, final byte checks and timeouts
when interpreting them.

## Reproduction and reporting

Use [the pilot procedure](../explicit-edit-pilot.md) and a fresh output directory.
The source revision and selected task/fixture metadata must match. Record the
litecode source revision once Git history is available, exact profile/model and
auth mode without secrets, tool/newline policy, time/call/output limits and retry
policy. Run all selected tasks, and retain failures and incomplete runs.

For a general performance claim, repeat paired trials with the same task set and
limits; report per-task outcomes, variability, termination, infrastructure failures
and usage availability. Never merge runs with different policies into one score.
The repository does not manufacture a new model evaluation from old trajectories
or offline patch replays.
