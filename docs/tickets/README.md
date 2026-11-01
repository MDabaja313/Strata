# Implementation backlog

Only STR-001 documentation and its commit/push for independent review are currently authorized. STR-002's scope is acceptable to the owner, but execution waits for STR-001 to pass review and be merged, followed by explicit owner authorization on a separate feature branch. These tickets are reviewable contracts, not permission to execute. The owner approves each execution scope. Codex owns architecture/protocol/contracts and independent review; Claude Code owns application implementation for STR-002 onward. No ticket permits self-merge.

| Ticket | Owner | Priority | Dependencies | Deliverable / gate |
|---|---|---|---|---|
| [STR-001](STR-001.md) | Codex | Mandatory | Conditional STR-000 approval | Revised architecture and workflow documentation, owner review |
| [STR-002](STR-002.md) | Claude | Mandatory | STR-001 reviewed/merged; explicit execution authorization | Minimal locked Python package and offline checks |
| [STR-003](STR-003.md) | Claude | Mandatory | STR-002 | Data contracts, validation, synthetic fixtures |
| [STR-004](STR-004.md) | Claude | Mandatory | STR-003 | Explicit acquisition and frozen validated inputs |
| [STR-005](STR-005.md) | Claude | Mandatory | STR-003 | Six features and execution-aligned labels |
| [STR-006](STR-006.md) | Claude | Mandatory | STR-005 | Month grouping and label eligibility |
| [STR-007](STR-007.md) | Claude | Mandatory | STR-003 | Exact self-financing backtester |
| [STR-008](STR-008.md) | Claude | Mandatory | STR-005, STR-007 | Momentum, equal-weight, SPY baselines |
| [STR-009](STR-009.md) | Claude | Mandatory | STR-006, STR-008 | Ridge and fixed development selection |
| [STR-010](STR-010.md) | Claude | Optional | STR-009; separate approval | Prespecified secondary random forest |
| [STR-011](STR-011.md) | Claude | Mandatory | STR-004, STR-006-009 | Reproducible runner, register, mode gates |
| [STR-012](STR-012.md) | Claude | Mandatory | STR-011 | Mandatory metrics and academic report |
| [STR-013](STR-013.md) | Claude; Codex review | Mandatory | STR-012; included optional tickets complete | Audit preparation and owner-approved freeze |
| [STR-014](STR-014.md) | Claude | Mandatory, separately gated | STR-013 and explicit final authorization | Frozen final evaluation and report |
| [STR-015](STR-015.md) | Claude | Optional | STR-009; separate approval | Momentum-only Ridge ablation |
| [STR-016](STR-016.md) | Claude | Optional | STR-012; separate approval | Paired block-bootstrap uncertainty |

STR-010 retains its proposed random-forest identity but is optional. STR-012's mandatory report excludes bootstrap; uncertainty work is isolated in STR-016. The ablation is isolated in STR-015. Optional IDs do not imply that they must be completed before higher-numbered mandatory tickets.

STR-005/006/007 can be verified with synthetic data before vendor acquisition succeeds, but end-to-end mandatory M4 requires STR-004's accepted snapshot. Physical module layout may evolve within approved responsibilities; material contracts require owner approval and Codex review.

Every handoff identifies scope, changed behavior, commands/results, limitations, experimental records where applicable, and holdout status. Codex reviews independently; the owner decides merges. See [validation gates](../validation.md).
