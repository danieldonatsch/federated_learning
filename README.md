# Federated Learning Toy Example

The goal of this piece of code is to explore federated learning.

## Train an MNIST Classifier with Federated Learning

### Set up

The `run.py` script sets up a server and ten nodes.
Each node holds 6k training images, the server 10k test images.
The image sets are created randomly but non-overlapping.

### Training Process

1. The server (code in `server.py`) sends as first step the model weights to all nodes.
2. Each node (code in `node.py`) runs one training epoch (or several, it is a parameter).
3. The server collects from every node the model parameters.
4. The server creates a new model by averaging the collected weights.
5. The server runs the newly merged model and also each node's model once on the test set.
6. The next round starts by going pack to step 1, sending the merged model weights to all noded

## Results

After about 15 rounds of training, the models became stable with the used (default) parameters.
It reached an accuracy of about 98%.

Training the same model in a centralized manner reached an accuracy of 99%.

As a mix of ensemble and federated learning, the code computes after every round two an ensemble results.
To do so, it sums on one hand the probabilities of each node model's result to get the prediction.
It also considers a majority vote approach.
Both these results are similar, in some cases slightly better, than the merged model's result.
However, also this approach did not reach the accuracy of the model trained in centralized manner.

![Results after each round](test_results/loss_and_accuracy_curve.png)

![Close up of the results of the last rounds](test_results/loss_and_accuracy_curve_close-up.png)

