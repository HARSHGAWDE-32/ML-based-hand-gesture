# Troubleshooting

## Drag dropped or cancelled after tracking loss
<!-- demo: drag_drop -->
If the camera loses your hand during a drag, the app releases the held left mouse button immediately to prevent it from getting stuck. Bring your hand back into view, open the pinch, then make a new thumb-index pinch and hold for 0.35 seconds. A normal drop happens when you leave the pinch pose while still tracked.

## Emergency stop by fist or global hotkey
<!-- demo: emergency_fist -->
A closed fist requires a 2.5-second hold. Ctrl+Alt+S stops instantly even while another app is focused. Both disarm controls and release any held mouse button. Esc stops and exits the preview while it has focus. Press Space to re-arm in the preview.

## Steady-palm play/pause deadzone
<!-- demo: play_pause_palm -->
Hold the open palm within a radius of 2.5% of the camera frame width from its starting point for 2.0 seconds. Moving outside that radius restarts the timer. The countdown appears after 0.35 seconds. The toggle fires once per steady hold. Leaving the pose or moving outside the radius resets it.

## Camera margin box and desktop mapping
<!-- demo: open_palm -->
Move your palm center inside the drawn camera rectangle to cover the virtual desktop. The default rectangle spans 18% to 85% of the image width and 15% to 78% of its height. The cursor reaches the desktop edges just inside the rectangle and clamps at the desktop borders.
