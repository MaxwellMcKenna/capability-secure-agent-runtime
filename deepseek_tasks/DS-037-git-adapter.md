id: DS-037
title: Oldworld git adapter

Implement a git repository adapter as AI-native affordances.

Modify ONLY:
- src/agent_environment_lab/ai_native/oldworld_git.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_oldworld_git.py

Use stdlib only, subprocess argv lists, shell=False.

Requirements:
- Dataclasses: GitStatus, GitDiffSummary.
- Adapter root-scoped and requires repo path.
- Methods: is_repo, status, diff_stat, current_branch, log(limit), run_readonly(args).
- Deny mutating commands in run_readonly.
- Tests create temp git repo if git available; otherwise skip via unittest.skipIf.

Output full file blocks only, then === DONE ===
