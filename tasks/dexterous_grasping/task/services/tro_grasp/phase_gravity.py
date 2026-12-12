"""When target gravity turns on during an episode."""


def gravity_enabled_after_action(previous, phase_index, step):
    """Latch on at lift/hold, or at step 120 at the latest; never turn off."""
    return previous | (phase_index >= 2) | (step >= 120)
