import pytest

from deadlineai.decision import Action, AEBRiskRegionDecision, DecisionConfig, NormalizedRegion
from deadlineai.detector.base import Detection


def person_at(cx: float, cy: float, *, score: float = 0.9) -> Detection:
    return Detection((cx - 5, cy - 5, cx + 5, cy + 5), score, 1, "person")


@pytest.fixture
def policy():
    return AEBRiskRegionDecision(
        DecisionConfig(
            confidence_threshold=0.5,
            warning_region=NormalizedRegion(0.2, 0.2, 0.8, 1.0),
            critical_region=NormalizedRegion(0.4, 0.5, 0.6, 1.0),
        )
    )


@pytest.mark.parametrize(
    ("detection", "expected"),
    [
        (person_at(10, 10), Action.CLEAR),
        (person_at(30, 30), Action.WARN),
        (person_at(50, 70), Action.BRAKE),
    ],
)
def test_clear_warn_brake(policy, detection, expected):
    decision = policy.decide([detection], frame_width=100, frame_height=100)
    assert decision.action is expected


def test_most_conservative_detection_wins(policy):
    decision = policy.decide(
        [person_at(30, 30), person_at(50, 70)], frame_width=100, frame_height=100
    )
    assert decision.action is Action.BRAKE


def test_ignores_low_confidence_and_non_person(policy):
    low_confidence = person_at(50, 70, score=0.49)
    non_person = Detection((45, 65, 55, 75), 0.99, 3, "car")
    decision = policy.decide([low_confidence, non_person], frame_width=100, frame_height=100)
    assert decision.action is Action.CLEAR


def test_invalid_region_is_rejected():
    with pytest.raises(ValueError, match="between 0 and 1"):
        NormalizedRegion(-0.1, 0.2, 0.8, 1.0)


def test_critical_region_must_be_inside_warning_region():
    with pytest.raises(ValueError, match="contained"):
        DecisionConfig(
            warning_region=NormalizedRegion(0.2, 0.2, 0.8, 0.8),
            critical_region=NormalizedRegion(0.1, 0.1, 0.9, 0.9),
        )
