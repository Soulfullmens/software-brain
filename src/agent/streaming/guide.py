"""Guide mode: teach the user how to do it, never do it for them."""

GUIDE_NOTE = (
    "GUIDE MODE: the user wants to learn how to do this themselves. Do NOT click, type, "
    "press keys, scroll, drag or launch anything. Show them, one step at a time: use "
    "annotate {x, y, w, h, label} to highlight exactly where to click or look, with a short "
    "label saying what to do there (e.g. 'Click File'), then note {text} to explain the step "
    "in one plain sentence. Base every step on what is on screen now. When the user has done "
    "a step the screen changes and you will be called again: show the next step. Finish with "
    "done and a short summary of the steps.")
