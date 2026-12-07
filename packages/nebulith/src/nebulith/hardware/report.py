from dataclasses import asdict

from nebulith.hardware.advisor import advise
from nebulith.hardware.estimator import estimate_memory
from nebulith.hardware.profile import ModelProfile
from nebulith.hardware.throughput import estimate_throughput
from nebulith.protocol.estimate import (
    AdviceItem,
    EstimateReport,
    MemoryBreakdown,
    ThroughputReport,
)
from nebulith.protocol.hardware import HardwareSnapshot
from nebulith.spec.job import TrainingJob


def estimate_report(
    job: TrainingJob, profile: ModelProfile, hardware: HardwareSnapshot
) -> EstimateReport:
    result = estimate_memory(job, profile)
    return EstimateReport(
        estimate=MemoryBreakdown(**asdict(result), per_device_bytes=result.per_device_bytes),
        advice=[
            AdviceItem(
                code=item.code, level=item.level, message=item.message, changes=dict(item.changes)
            )
            for item in advise(job, profile, hardware)
        ],
        throughput=ThroughputReport(**asdict(estimate_throughput(job, profile, hardware))),
    )
