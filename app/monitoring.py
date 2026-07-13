import numpy as np
from prometheus_client import Counter, Gauge
from scipy.stats import ks_2samp
from collections import deque

# Setup Prometheus Metrics
REQUEST_COUNT = Counter("api_requests_total", "Total requests", ["endpoint", "status"])
CPU_USAGE = Gauge("system_cpu_usage_percent", "System CPU utilization")
RAM_USAGE = Gauge("system_ram_usage_percent", "System RAM utilization")

# Setup Aspect Ratio Drift Monitoring
aspect_ratios_history = deque(maxlen=100)
# Populate baseline with typical training aspect ratios (centered around 1.4)
baseline_aspect_ratios = np.random.normal(loc=1.4, scale=0.1, size=100)


def check_data_drift(new_aspect_ratio):
    aspect_ratios_history.append(new_aspect_ratio)

    if len(aspect_ratios_history) < 100:
        return False  # Wait for baseline accumulation (e.g. at least 100 requests)

    # Run two-sample Kolmogorov-Smirnov test
    stat, p_value = ks_2samp(list(aspect_ratios_history), baseline_aspect_ratios)

    # If p-value < 0.05, the distributions are mathematically different
    if p_value < 0.05:
        print(
            f"ALERT: Data drift detected! Aspect ratio distribution has shifted. p-value={p_value:.4f}"
        )
        return True
    return False
