Round 1 of Task 3, kept for the record. Off-policy teacher responses, on-policy student rollouts, student banks and
the quality runs were sampled through HF generate, which also applied the checkpoints' default repetition penalty
(1.1), so they are not pure temperature-1 samples. The speculative benchmark used our own sampler and was unaffected,
but its drafts were trained on those samples. Superseded by the results one level up (commit d295f42 fixes sampling).
