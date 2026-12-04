def gradient_descent_step(x, gradient_fn, learning_rate):
    """
    x: current position (scalar float or NumPy array)
    gradient_fn: function taking x, returning the gradient at x (same
        shape as x)
    learning_rate: a small positive float

    Returns:
        The next position, one gradient-descent update from x.
    """
    return x - gradient_fn(x) * learning_rate


def gradient_descent(x0, gradient_fn, learning_rate, num_steps):
    """
    x0: starting position
    gradient_fn, learning_rate: same as gradient_descent_step
    num_steps: number of update steps to run

    Returns:
        A list of length num_steps + 1: x0, followed by the position
        after each update.
    """
    values = [x0]

    for step in range(num_steps):
        values.append(gradient_descent_step(values[-1], gradient_fn, learning_rate))

    return values
