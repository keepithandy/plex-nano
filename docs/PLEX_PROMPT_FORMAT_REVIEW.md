# M11 prompt format review

The recorded M11 run copied two familiar lines but failed on two unseen lines. Both changing the copy delimiter and using the console prompt caused immediate stopping in the recorded probes. These small samples do not establish the cause.

## Existing evidence

The [M12-A diagnostic](PLEX_M12_A_SOURCE_CONDITIONING.md) compares the original and console formats with correct output prefixes supplied. The [M11 investigation](PLEX_M11_FINAL_INVESTIGATION_M12_PLAN.md) describes the earlier autonomous results. Review saved local results before repeating GPU work.

## Proposed comparison

Use the frozen M11 checkpoint and the four already exposed lines. For each line, compare the original prompt with a version changing only the final space after `Copy:` to a newline. Keep the source and decoding policy identical. Record the first token, its rank relative to the expected first token, and the difference between the stop token and the best code token. Compare with the existing console format evidence separately because it changes several things at once.

If only the delimiter change causes stopping, the result supports sensitivity to that boundary. If unseen lines fail in the original format too, source copying remains a separate problem. Neither result establishes performance on new code.

## Review scope

This is a proposed comparison for review. No new diagnostic runner, GPU execution, training, checkpoint changes or holdout access are included. Check existing first-token evidence for the delimiter comparison before implementing anything new.
