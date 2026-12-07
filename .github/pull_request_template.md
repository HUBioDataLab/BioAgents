<!--
Title: a conventional commit, e.g. `fix(planner): fit the fallback node to the run budget`.
CI checks it, and it becomes the squash commit.
-->

## Why

<!-- The problem, in a sentence or two. Link the issue. -->

## What changed

<!-- The approach, and anything a reviewer would not guess from the diff. -->

## How it was verified

<!--
The test that would have caught the bug or pins the feature, by name.
For behaviour a test cannot reach (a real model, a GPU), what you ran and what you saw.
-->

## Checklist

- [ ] I have read every line of this diff myself, including the parts an agent wrote.
- [ ] A test fails without this change and passes with it (or the PR is a pure refactor and says so).
- [ ] `make check` passes locally.
- [ ] No gate was loosened. If one was, the reason is above and the PR carries `gates:approved`.
- [ ] Every new `noqa` / `type: ignore` / `pragma: no cover` / skip says why, on the line or above it.
