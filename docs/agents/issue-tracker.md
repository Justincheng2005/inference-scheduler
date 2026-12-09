# GitHub issue tracker

Use `gh` for issues in `Justincheng2005/inference-scheduler`.
Verify the target with `gh repo view --json nameWithOwner` before publishing.

- Read issues with `gh issue view` and find them with `gh issue list`.
- Publish one issue per approved ticket. Pass multiline bodies with `--body-file`.
- Publish blockers first. Use native blocked-by links when available.
  Otherwise, list the blocking issue numbers in the ticket body.
- If the source is a GitHub issue, link each ticket as a sub-issue
  when supported. Otherwise, reference the parent in the ticket body.
- Use `gh issue edit` for labels and `gh issue comment` for comments.

**PRs as a request surface: no.**
