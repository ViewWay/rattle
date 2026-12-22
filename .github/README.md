# Cloud validation

`Verify target declarations` runs on pushes to `ci/aarch64-target-validation`
and can be dispatched manually. It uses native x86-64 Ubuntu runners; nothing
needs to compile on a Mac. It validates target declarations, not ARM64 codegen.

The workflow follows `rattle/bootstrap.sh`, splitting at stages 1–5 so each
job has its own six-hour limit. Stage 1 includes building AnTT (stage 0).
The stage-4/stage-5 byte comparison is preserved. After that, Bazel runs
`//compiler/resolve/tests:resolve_tests_run`, including `editions_and_targets`.
This is a focused runtime regression suite, not a full proof audit.

Checkpoints are tar archives to preserve links and executable permissions.
Each is transferred only between jobs in the same run at the same commit.
Proof caches are never restored from other commits or external caches.
Do not use a checkpoint from an untrusted run. Successful checkpoints expire
after one day; logs, including failure logs, expire after seven days.

Hosted runners have less memory than the upstream recommendation of 32 GiB.
The workflow limits AnTT/Cargo jobs to two, but OOM, disk exhaustion or a
single stage exceeding six hours can still fail a run. This first run measures
those limits; a failure is not a passed validation. A failed job can be rerun
on GitHub, reusing its successful predecessor's artifact while it remains.

No self-hosted runner or paid larger runner is selected. Actions storage and
usage remain subject to the account's GitHub quota and billing settings.
