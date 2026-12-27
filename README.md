# gpt-from-scratch

## Gradient descent get_minimum.py
Estimates the x that minimizes f(x) = x². Starts at `init` and takes `iterations` steps opposite to the derivative, with the step size scaled by the learning rate. In training, the function being minimized is the loss.

## Activation functions (`sigmoid_relu.py`)
Each neuron computes a score, `w * x + b`. An activation then transforms it.

- **ReLU:** scores below 0 become 0, and the rest pass through. A concern
  doesn't count until it crosses a threshold, which is set by the bias.
- **Sigmoid:** squashes a score into 0 to 1, read as the chance the answer is yes.

Without activations, stacked layers would collapse into a single straight line.

## ('softmax.py')
To decide which token is next, we create a probability distribution of scores/probabilities for all tokens. Subtract max value to prevent overflow for when inputs are large 