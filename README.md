# gpt-from-scratch

When we are given inputs x, we pass through these inputs into thousands of different neurons. Neurons are activations, which all have their own respective weights and biases. Within a neuron we compute the dot product of input x and the weights (how much we think each x input matters when predicting output y). The dot product computes how much the point in space x (each characteristic of x) and point w (each weight) point in the same direction. With a larger numbers representing increasing success of matching the pattern. Every neuron takes the input of the previous set of neurons. A neuron is a function and outputs a single float which represents its success pattern matching. Then techniques can be used to express its confidence, by providing a probability distribution of the percent chance that is the output y is true. We then calculate its cost by squaring the distribution and its difference to the real answer and summing all costs. A lower number is better since there is little MSE, basically telling us how bad the weights and biases are when predicting a known value y. Average that accorrs  

## Gradient descent (`get_minimum.py`)
Estimates the x that minimizes f(x) = x². Starts at `init` and takes `iterations` steps opposite to the derivative, with the step size scaled by the learning rate. In training, the function being minimized is the loss.

## Activation functions (`sigmoid_relu.py`)
Each neuron computes a score, `w * x + b`. An activation then transforms it.

- **ReLU:** scores below 0 become 0, and the rest pass through. A concern
  doesn't count until it crosses a threshold, which is set by the bias.
- **Sigmoid:** squashes a score into 0 to 1, read as the chance the answer is yes.

Without activations, stacked layers would collapse into a single straight line.

## Softmax (`softmax.py`)
To decide which token is next, we create a probability distribution of scores/probabilities for all tokens. Subtract max value to prevent overflow for when inputs are large 

## Cross Entropy (`loss.py`)
When given predictions (probability distributions), we measure loss as how suprised the model is that the given input is the correct answer. If a high probability is given and its right, the loss is low. And if the correct answer was of low probability then the loss is higher. Meaning, lower loss the better with 0 being the perfect prediction.

## Linear Regression (Forward) (`linear_regression.py`)
Compute matrix multiplication of inputs and their weights. Then compute Mean Squared Error making all errors positive and punishing large errors.

## Linear Regression (Training) (`linear_regression_training.py`)
Given X, our explanatory variables (inputs) we calculate a prediction with initial weights, with that prediction we determine the gradient by comparing our predicted distribution and the actual distribution, this will tell us which way to shift the weights so that the we represent the actual distribution. For example, input variable x may not impact the actual output y at all, the weight will be 0. But, if y is positively correlated 

## Neural Network Neuron (`neuron.py`)
The single neuron in the neural networks takes multiple variable inputs then computes/multiplies how much the inputs matter (weight) adds all of the inputs scores with respective bias then outputs the activated total as one number.

## Back Propisiton (`backprop.py`)
Calculate the loss with respect to bias, then the loss with respect to the weights. This portrays, which weights are contributing to loss the most. This will return a nx1 matrix where the weights furthest from 0 have precendence in which metric to blame for the error. Also, a sign will determine the direction to change the weights. For example, if a predicted 20% chance of Y being true is calculated, and Y is true. Then, what led to the error? Take that Z, then back propogate to the neuron's weights to determine the main culprit. 

## Multi Layer Back Propisition (`multi_layer_backprop.py`)

## Multi Layer Perceptron (`mlp.py`)

## Weight Initialization (`weight_init.py`)

## Pytorch Basics (`pytorch_basics.py`)

## Normalization (`normalization.py`)

## Batch Normalization (`batch_normalization.py`)

## RMS Normalization (`rms_normalization.py`)

## Training Loop (`training_loop.py`)



