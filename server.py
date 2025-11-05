import json
import matplotlib.pyplot as plt
import os
import torch

import torch.nn.functional as F


class Server:
    def __init__(self, model, nodes: list, test_data_loader, node_weights: list = None, device=torch.device("cpu")):
        """Initializes the "central server" which coordinates the federated learning

        :param model: Pytorch model which is supposed to be trained
        :param nodes: list of Nodes objects. Can also be set through
        :param test_data_loader: a pytorch data loader with the test data set
        :param node_weights: (optional) list of weights which are used to average the nodes' model parameters
            (Default is equal weights)
        :param device: (optional) Pytorch device (Default: 'cpu')
        """
        self.device = device
        self.model = model
        self._nodes = nodes
        self.node_weights = node_weights
        self.test_data_loader = test_data_loader

        self.test_results = {node.name: {'loss': [], 'acc': []} for node in self._nodes}
        self.test_results['server'] = {'loss': [], 'acc': []}

        if self.node_weights is None:
            self._set_equal_node_weights()

    def _set_equal_node_weights(self):
        """Sets the weight of the nodes to 1/n where n is the number of nodes."""
        self.node_weights = [1.0 / len(self._nodes)] * len(self._nodes)

    @property
    def nodes(self):
        return self._nodes

    @nodes.setter
    def nodes(self, nodes):
        if len(nodes) != len(self.node_weights):
            print(f"Node weights set to {1.0/len(nodes)}")
            self._set_equal_node_weights()
        self._nodes = nodes

    def _train_each_node(self, epochs, log_interval=10, dry_run=False) -> None:
        for node in self._nodes:
            node.train(epochs, log_interval, dry_run)

    def update_server_model(self) -> None:
        """Computes the new server model by averaging all the trained node models
        """
        # Collect all node model states
        node_states = [node.get_model_state() for node in self._nodes]

        model_state = self.model.state_dict()
        # Sum all model states with the given weights
        for key in model_state.keys():
            model_state[key] = sum([weight * state[key] for weight, state in zip(self.node_weights, node_states)])

        # Update the server model
        self.model.load_state_dict(model_state)

    def update_node_models(self) -> None:
        """Sends the server model to each of the nodes
        """
        server_state_dict = self.model.state_dict()
        for node in self._nodes:
            node.update_model(server_state_dict.copy())

    def run_training(self, num_rounds: int, epochs=1, log_interval=10, dry_run=False) -> None:
        """Runs the training for num_rounds.

        Trains each node, then averages the results to the new model and distributes it.

        :param num_rounds: number of rounds
        :param epochs: number of epochs each node should train in one round
        :param log_interval: number of batches until a log message is written to the console. (Default: 10)
        :param dry_run: flag to indicate dry runs: The training stops after first batch
        :return: None
        """
        # Now we can do the training iterations
        for r in range(1, num_rounds + 1):
            print(f"\n*** Training round {r:d} ***\n")
            self.update_node_models()
            self._train_each_node(epochs=epochs, log_interval=log_interval, dry_run=dry_run)
            self.update_server_model()

            for i, node in enumerate(self.nodes):
                print(node.name)
                self.run_test(round_num=r, node_num=i)

            print(f"\n*** Merged model after round {r:d}")
            self.run_test(round_num=r)
            print(" ")

            print(self.test_results)
        with open(os.path.join('test_results', 'results.json'), 'w') as of:
            json.dump(self.test_results, of)



    def train_one_after_the_other(self, num_rounds, epochs=1, log_interval=10, dry_run=False) -> None:
        """Trains each node, but one after each other and share inbetween each time the weights.

        This should lead to the same result as a centralized training and is mostly a health check!

        :param num_rounds: number of rounds
        :param epochs: number of epochs each node should train in one round
        :param log_interval: number of batches until a log message is written to the console. (Default: 10)
        :param dry_run: flag to indicate dry runs: The training stops after first batch
        :return: None
        """
        # Now we can do the training iterations
        for r in range(1, num_rounds + 1):
            print(f"\n*** Training round {r:d} ***\n")

            for node in self._nodes:
                node.update_model(self.model.state_dict())
                node.train(epochs=epochs, log_interval=log_interval, dry_run=dry_run)
                # Get the model state
                self.model.load_state_dict(node.get_model_state())

            self.run_test(round_num=r)

    def run_test(self, round_num: int, node_num=-1) -> None:
        """Evaluates the model with one run over the test set.

        Either the centralized model can be tested by setting node number to -1 (Default value)
        or the model of one node can be tested.

        :param round_num: Number of the round after which the test run is performed
        :param node_num: Node number which should be tested. -1 selects the centralized model. (Default: -1)
        :return:
        """
        # Get model.
        if node_num < 0:
            model = self.model
            model_name = 'server'
        else:
            model = self._nodes[node_num].model
            model_name = self._nodes[node_num].name

        model.eval()
        test_loss = 0
        correct = 0
        with torch.no_grad():
            for data, target in self.test_data_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                test_loss += F.nll_loss(output, target, reduction='sum').item()  # sum up batch loss
                pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
                correct += pred.eq(target.view_as(pred)).sum().item()

        test_loss /= len(self.test_data_loader.dataset)
        accuracy = correct / len(self.test_data_loader.dataset)
        self.test_results[model_name]['acc'].append(accuracy)
        self.test_results[model_name]['loss'].append(test_loss)

        print(f"Test set: Average loss: {test_loss:.4f},",
              f"Accuracy: {correct}/{len(self.test_data_loader.dataset)} ({accuracy:.1%})")

        rand_samples = torch.randint(low=0, high=target.size(0), size=(16,))
        plt.figure(figsize=(32, 18))
        for i, sample_ind in enumerate(rand_samples):
            idx = sample_ind.item()
            plt.subplot(4, 4, i + 1)
            plt.title(f"Prediction: {pred[idx].item()}, Target {target[idx].item()}")
            plt.imshow(data[idx, 0, :, :].cpu(), cmap='gray', vmin=-0.4242, vmax=2.8215)
        plt.savefig(os.path.join('test_results', f'{model_name.replace(" ", "_")}_round={round_num:02d}.png'))
        plt.close()

    def plot_training_progress(self):

        plt.figure()
        plt.subplot(1, 2, 1)
        plt.title("Accuracy per Round")
        for key, value in self.test_results.items():
            line_style = '-' if key == 'server' else '--'
            plt.plot(value['acc'], line_style,label=key)
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.title("Loss per Round")
        for key, value in self.test_results.items():
            line_style = '-' if key == 'server' else '--'
            plt.plot(value['loss'], line_style, label=key)
        plt.legend()

        plt.show()