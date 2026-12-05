# Independent reviewer brief

Review the Run 3 resolved hadronic top tagger and decide whether the evidence supports the reconstructed-top assignment, the frozen 2022EE simulation evaluation, and eventual use in a four-top sensitivity fit. Limit the task to read-only review and local software checks.

1. **Selection and labels.** Trace the selected jets and original indices through candidate building. Check the three b-role assignments, W-jet interchange symmetry, exact b-role truth matching and exclusion of ambiguously matched assignments from the negative class.
2. **Thresholds and decoding.** Check that frozen thresholds depend only on calibration background. Test packed decoding against the direct decoder near score and tag-count ties. Distinguish per-trijet fake rates from event pass rates after decoding.
3. **Independence and uncertainty.** Review the event keys, checkpoint hashes, file windows, train/calibration/test separation and the paired counts. Where aggregate results are supplied, recompute the published rates and gains. Check how sparse categories, signed generator weights, and a single nominal file per evaluation fold affect the interpretation.
4. **High jet multiplicity.** Assess the nominal sample size and the achieved background pass rate in the high-jet bins. Interpret enriched top-pair results as stress tests of the nominal thresholds. Assess the overlap and normalization requirements before merging enriched and nominal samples.
5. **Training and model choice.** Inspect the hard-negative objective, bounded mass prior, exclusion masks, and decoded checkpoint criterion. Check the controls for access to other jets and trace the saved model choice into the independent evaluation and scoring bundle.

Return findings in severity order with a file and line or JSON field, the evidence checked, and the smallest validation or fix. State which checks reproduced and which require aggregate results or access to study inputs. Give separate go/no-go decisions on the **background census**, **training ablations**, and **use in an expected-sensitivity fit**.
