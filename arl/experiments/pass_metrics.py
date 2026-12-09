from collections import Counter
from statistics import pstdev


def pass_at_1_std(round_passed, round_scored):
    rates = [passed / scored for passed, scored in zip(round_passed, round_scored) if scored]
    return pstdev(rates) if rates else None


class TaskPassCounts:
    """Count scored attempts by task and by sampling round."""

    def __init__(self, samples):
        self.scored = Counter()
        self.passed = Counter()
        self.round_scored = [0] * samples
        self.round_passed = [0] * samples

    def record(self, task, reward, tid):
        passed = reward >= 1
        self.scored[task] += 1
        self.passed[task] += passed
        if tid is not None:
            # Rollout assigns tid = task index * samples per task + sample index.
            sample_index = tid % len(self.round_scored)
            self.round_scored[sample_index] += 1
            self.round_passed[sample_index] += passed

    def sum_pass_rates(self):
        return sum(self.passed[task] / count for task, count in self.scored.items())

    def mean_pass_at_1(self):
        return self.sum_pass_rates() / len(self.scored) if self.scored else None

    def pass_at_1_std(self):
        # Legacy records without trajectory IDs cannot be aligned across tasks.
        if sum(self.round_scored) != self.scored.total():
            return None
        return pass_at_1_std(self.round_passed, self.round_scored)
