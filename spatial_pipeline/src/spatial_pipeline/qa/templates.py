"""English templates filled with clip-relative times and object phrases."""

QUESTIONS = {
    "T1": (
        "At {time:.2f} seconds, what is the closest distance in meters between "
        "the visible surfaces of the {a} and the {b}?"
    ),
    "T2": (
        "At {time:.2f} seconds, if I stand by the {a} and face the {b}, is the {c} "
        "to my front-left, front-right, back-left, or back-right?"
    ),
    "T3": (
        "From {start:.2f} to {end:.2f} seconds, which way does the {a} move in the scene "
        "using the camera's viewpoint at the start of that interval: forward, backward, left, or right?"
    ),
    "T4": (
        "What best describes the camera's overall path through the clip: "
        "straight, left turn, right turn, or u-turn?"
    ),
}
