# Aggregate results

Each relative table name is also the source path in the evidence archive. All regrouped numeric columns are sums. The first columns identify the group. The Rows column counts source records per group. A blank means all observations in that group lack a defined value. Counts can refer to different projections of the same audit. Division by Rows is meaningful only for quantities measured once per source record.

| Table | Grouping or scope | Quantities summed |
|---|---|---|
| [radius/Hits.csv](radius/Hits.csv) | Original aggregate rows | As recorded |
| [radius/Boundary.csv](radius/Boundary.csv) | Original aggregate rows | As recorded |
| [radius/Trusted.csv](radius/Trusted.csv) | Original aggregate rows | As recorded |
| [radius/Ties.csv](radius/Ties.csv) | Original aggregate rows | As recorded |
| [replica/Breakdown.csv](replica/Breakdown.csv) | Original aggregate rows | As recorded |
| [pair/Table.csv](pair/Table.csv) | Original aggregate rows | As recorded |
| [holdout/Summary.csv](holdout/Summary.csv) | arm case | trials base refined caseWin caseTie caseLoss |
| [switch/Summary.csv](switch/Summary.csv) | arm case | settings splitChase safe survey burst |
| [large/Hits.csv](large/Hits.csv) | reverse | k C S L D K AC SP |
| [small/Trials.csv](small/Trials.csv) | tag q | initial A B adaptive prefix v0 v_adaptive v_prefix |
| [small/Hits.csv](small/Hits.csv) | source q reverse | cos s_norm csls dual reciprocal |
| [anchor/Greedy.csv](anchor/Greedy.csv) | rule b | optimum family_greedy assignment_greedy best_per_person gap |
| [study/Cases.csv](study/Cases.csv) | tier design | errors C A F adaptive fixed |
| [shield/Cases.csv](shield/Cases.csv) | law policy | C paid panelWrong poolWrong apparentWrong apparentPoolWrong |
| [overlap/Results.csv](overlap/Results.csv) | cohort law rule | paid full wrong pooled poolWrong |
| [blind/Summary.csv](blind/Summary.csv) | condition policy over the all group only | trials paid joint wrong pooled poolWrong |
| [focus/Summary.csv](focus/Summary.csv) | tag regime method over the all group only | trials full pooled signs poolSigns false paid |
