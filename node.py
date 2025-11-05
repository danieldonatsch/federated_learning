import time
import torch
import torch.nn.functional as F
from tqdm import tqdm

class Node:
    def __init__(self, data_loader, model, optimizer, scheduler=None, name='node', device=torch.device("cpu")):
        """Initializes a Node object

        :param data_loader: pytorch data loader with the data the node has (and uses for training)
        :param model: the model, which the node is supposed to train
        :param optimizer: the optimizer used in the learning
        :param scheduler: (optional) a scheduler which adjusts the learning rate
        :param name: (option) name of the node (Default is 'node')
        :param device: (optional) torch device (Default is 'cpu')
        """
        self.data_loader = data_loader
        self.device = device
        self._model = model
        self.name = name
        self.optimizer = optimizer
        self.scheduler = scheduler

        print(f"Node '{self.name}' initialized")


    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, new_model):
        self._model = new_model

    def update_model(self, new_state_dict) -> None:
        """Replaces the node's model state dict with the new state dict.

        :param new_state_dict: model state dict
        :return: None
        """
        self._model.load_state_dict(new_state_dict)

    def get_model_state(self):
        """Returns the model state dict of this nodes' model

        :return: pytorch model state dict
        """
        return self._model.state_dict()


    def train(self, epochs=1, log_interval=10, dry_run=False) -> None:
        """Runs 'epochs' numer of training epochs on the node and its data.

        :param epochs:
        :param log_interval:
        :param dry_run:
        :return:
        """
        self._model.train()
        # Run epochs time...
        for epoch in range(epochs):
            # Process each batch
            for batch_idx, (data, target) in (
                    tqdm(enumerate(self.data_loader), disable=(log_interval>0),desc=f"Train {self.name} Epoch {epoch+1:2d}")):
                data, target = data.to(self.device), target.to(self.device)
                self.optimizer.zero_grad()
                output = self._model(data)
                loss = F.nll_loss(output, target)
                loss.backward()
                self.optimizer.step()
                if log_interval > 0 and batch_idx % log_interval == 0:
                    print(f"Train {self.name} Epoch {epoch+1:2d}\t",
                          f"[{batch_idx * len(data):4d}/{len(self.data_loader.dataset)}",
                          f"({batch_idx * len(data) / len(self.data_loader.dataset):3.0%})]\tLoss: {loss.item():.6f}")
                    if dry_run:
                        break

            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct = pred.eq(target.view_as(pred)).sum().item()
            print(f"Last batch of {self.name} of epoch {epoch+1}:",
                  f"\tLoss: {loss.item():.6f}",
                  f"\tAccuracy: {correct}/{pred.size(0)} ({correct / pred.size(0):.1%})")
            time.sleep(0.05)

            # Do a scheduler step, if we have a scheduler...
            if self.scheduler:
                self.scheduler.step()

            if dry_run:
                break
