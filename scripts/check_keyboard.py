"""Print every key pynput receives, to test keyboard input outside LeRobot. Press Esc to stop."""
from pynput import keyboard


def on_press(key):
    print(f"pressed:  {key}")
    if key == keyboard.Key.esc:
        return False          # returning False stops the listener


with keyboard.Listener(on_press=on_press) as listener:
    print("Press arrow keys, Shift, Ctrl, Space, Enter. Esc to stop.")
    listener.join()           # wait here until the listener stops