import numpy as np


class RiskMetrics:

    def __init__(self, final_values, initial_value):
        self.final_values = np.asarray(final_values, dtype=float)
        self.initial_value = initial_value

    def returns(self):
        return self.final_values / self.initial_value - 1

    def var(self, confidence=0.95):
        cutoff = np.percentile(self.final_values, (1 - confidence) * 100)
        return self.initial_value - cutoff

    def cvar(self, confidence=0.95):
        cutoff = np.percentile(self.final_values, (1 - confidence) * 100)
        tail = self.final_values[self.final_values <= cutoff]
        return self.initial_value - tail.mean()

    def probability_of_loss(self):
        return np.mean(self.final_values < self.initial_value)

    def probability_of_target(self, target):
        return np.mean(self.final_values >= target)

    def summary(self, confidence_levels=(0.95, 0.99)):
        result = {
            "mean": self.final_values.mean(),
            "median": np.median(self.final_values),
            "std": self.final_values.std(),
            "min": self.final_values.min(),
            "max": self.final_values.max(),
            "probability_of_loss": self.probability_of_loss(),
        }
        for level in confidence_levels:
            label = f"{level:.0%}"
            result[f"VaR {label}"] = self.var(level)
            result[f"CVaR {label}"] = self.cvar(level)
        return result
