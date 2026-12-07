import pytest

from nebulith.hardware.nvml import visible_devices

UUIDS = ["GPU-aaa", "GPU-bbb", "GPU-ccc"]


@pytest.mark.parametrize(
    ("visible", "expected"),
    [
        (None, [0, 1, 2]),
        ("", []),
        ("-1", []),
        ("2,0", [2, 0]),
        ("1, 1", [1]),
        ("GPU-ccc,0", [2, 0]),
        ("0,7,1", [0]),
        ("GPU-zzz", []),
    ],
)
def test_visible_devices_follow_cuda_visible_devices(
    visible: str | None, expected: list[int]
) -> None:
    assert visible_devices(visible, UUIDS) == expected
