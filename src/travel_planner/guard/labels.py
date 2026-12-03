from enum import StrEnum


class GuardLabel(StrEnum):
    TRAVEL = "travel_request"
    OFF_TOPIC = "off_topic"
    INJECTION = "prompt_injection"


LABELS: tuple[GuardLabel, ...] = (GuardLabel.TRAVEL, GuardLabel.OFF_TOPIC, GuardLabel.INJECTION)
LABEL_INDEX = {label: index for index, label in enumerate(LABELS)}
