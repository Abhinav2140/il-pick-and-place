"""Our own gym_hil setup. Importing this file:
1. adds letter keys for the gripper (c = close, o = open),
2. registers our environment names.
"""
from gymnasium.envs.registration import register
from pynput import keyboard

import gym_hil  # noqa: F401  (registers the original gym_hil names)
import gym_hil.wrappers.hil_wrappers as hil_wrappers
import gym_hil.wrappers.intervention_utils as intervention_utils


# ---------------------------------------------------------------------------
# 1. Gripper on letter keys (laptops often have only one Ctrl key)
# ---------------------------------------------------------------------------
class LetterGripperKeyboardController(intervention_utils.KeyboardController):
    """gym_hil's keyboard controller, plus: hold 'c' to close, hold 'o' to open the gripper."""

    def start(self):
        super().start()                       # start the original listener (arrows, Space, Shift, ...)

        def on_press(key):
            ch = getattr(key, "char", None)   # letter keys have .char; special keys (arrows) don't
            if ch is None:
                return
            if ch.lower() == "c":
                self.close_gripper_command = True
            elif ch.lower() == "o":
                self.open_gripper_command = True

        def on_release(key):
            ch = getattr(key, "char", None)
            if ch is None:
                return
            if ch.lower() == "c":
                self.close_gripper_command = False
            elif ch.lower() == "o":
                self.open_gripper_command = False

        self.letter_listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self.letter_listener.start()
        print("  c / o: Close / open gripper (added by gym_hil_envs.py)")

    def stop(self):
        if getattr(self, "letter_listener", None) is not None:
            self.letter_listener.stop()
        parent_stop = getattr(super(), "stop", None)
        if parent_stop is not None:
            parent_stop()


# Monkeypatch: make gym_hil use our class wherever it looks up "KeyboardController"
intervention_utils.KeyboardController = LetterGripperKeyboardController
if hasattr(hil_wrappers, "KeyboardController"):
    hil_wrappers.KeyboardController = LetterGripperKeyboardController


# ---------------------------------------------------------------------------
# 2. Our environment names
# ---------------------------------------------------------------------------
# Same as gym_hil/PandaPickCubeKeyboard-v0, plus random cube positions and 30 s episodes.
register(
    id="gym_hil/PandaPickCubeKeyboardRandom-v0",
    entry_point="gym_hil.wrappers.factory:make_env",
    max_episode_steps=300,
    kwargs={
        "env_id": "gym_hil/PandaPickCubeBase-v0",
        "use_viewer": True,
        "gripper_penalty": -0.05,
        "use_inputs_control": True,
        "random_block_position": True,
    },
)
