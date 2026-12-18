"""Pure state transitions for one simulated light."""

from dataclasses import dataclass

from src.data_preparation import TARGET_INTENTS

ON, OFF, DIM, UP = TARGET_INTENTS


@dataclass(frozen=True)
class LightState:
    on: bool = False
    brightness: int = 60


def reset_light() -> LightState:
    return LightState()


def apply_intent(state: LightState, intent: str) -> tuple[LightState, str]:
    """Apply a predicted intent, retaining brightness when the light is off."""
    if intent == ON:
        return LightState(True, state.brightness), "Light turned on."
    if intent == OFF:
        return LightState(False, state.brightness), "Light turned off. Brightness was stored."
    if intent in (DIM, UP):
        if not state.on:
            return state, "Light is off. Turn it on before adjusting brightness."
        delta = -20 if intent == DIM else 20
        brightness = max(10, min(100, state.brightness + delta))
        return LightState(True, brightness), f"Brightness set to {brightness}%."
    raise ValueError(f"Unsupported intent: {intent}")
