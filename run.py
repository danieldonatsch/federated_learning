import argparse
import json
import os
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import random_split
from torchvision import datasets, transforms

from models import ClassifierCNN
from node import Node
from server import Server


def get_data_loaders(device, num_nodes=10):
    """Loads the MNIST data, splits it in a test and 'num_nodes' training sets.

    :param device: torch.device, cpu, cuda, mps
    :param num_nodes: The number of nodes i.e. splits of the training data set.
    :return: list[training_data_loader], testdata_loader
    """
    train_kwargs = {'batch_size': args.batch_size}
    test_kwargs = {'batch_size': args.test_batch_size}

    if device == torch.device("cuda"):
        cuda_kwargs = {'num_workers': 1,
                       'pin_memory': True,
                       'shuffle': True}
        train_kwargs.update(cuda_kwargs)
        test_kwargs.update(cuda_kwargs)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
        ])
    training_set = datasets.MNIST('../data', train=True, download=True, transform=transform)
    testdata_set = datasets.MNIST('../data', train=False, transform=transform)

    if num_nodes > 1:
        # We split the training set in multiple sets!
        lengths = [1.0/float(num_nodes) for _ in range(num_nodes)]
        training_sets = random_split(training_set, lengths)
        train_loader = [torch.utils.data.DataLoader(dataset, **train_kwargs)
                        for dataset in training_sets]
    else:
        train_loader = [torch.utils.data.DataLoader(training_set, **train_kwargs)]
    # Test data loader is the same
    test_loader = torch.utils.data.DataLoader(testdata_set, **test_kwargs)

    return train_loader, test_loader


def get_device():
    """returns a torch.device(), dependent on the request via args and the availability.

    :return: torch.device
    """
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    use_mps = not args.no_mps and torch.backends.mps.is_available()
    if use_cuda:
        return torch.device("cuda")
    elif use_mps:
        return torch.device("mps")
    else:
        return torch.device("cpu")


def get_model():
    device = get_device()
    return ClassifierCNN().to(device)


def create_nodes(data_loaders: list):
    """Creates for each data Loader a Node() object

    :param data_loaders: list of pytorch data loaders
    :return: list of Node objects
    """
    device = get_device()
    nodes = []
    for i, data_loader in enumerate(data_loaders):
        model = get_model()
        optimizer = optim.Adadelta(model.parameters(), lr=args.lr)
        scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)
        nodes.append(Node(data_loader, model, optimizer, scheduler, f"Node {i+1}", device))
    return nodes


def main() -> None:
    """Runs the federated learning example.

    This function calls creates the MNIST data loaders and then builds the nodes.
    Then, a server is created and all the nodes attached to it.
    Finally, the training on the server (which calls the nodes' training) is run

    :return: None
    """

    torch.manual_seed(args.seed)

    # Create n Nodes
    device = get_device()

    # Get data loaders, for training and test data
    train_loaders, test_loader = get_data_loaders(device, 10)

    nodes = create_nodes(train_loaders)

    node_weights = [1.0/len(nodes)] * len(nodes)

    server = Server(
        model=get_model(),
        nodes=nodes,
        test_data_loader=test_loader,
        node_weights=node_weights,
        device=get_device()
    )

    with open(os.path.join('centralized_results', 'test_result_centralized_approach.json'), 'r') as of:
        server.test_results = json.load(of)

    server.run_training(args.rounds, args.epochs, args.log_interval, args.dry_run)
    #server.train_one_after_the_other(args.rounds, args.epochs, args.log_interval, args.dry_run)

    server.plot_training_progress()



if __name__ == '__main__':
    # Training settings
    parser = argparse.ArgumentParser(description='PyTorch Federated Learning Example')
    parser.add_argument('--batch-size', type=int, default=100, metavar='N',
                        help='input batch size for training (default: 64)')
    parser.add_argument('--test-batch-size', type=int, default=1000, metavar='N',
                        help='input batch size for testing (default: 1000)')
    parser.add_argument('--rounds', type=int, default=14, metavar='N',
                        help='number of rounds to train (default: 10)')
    parser.add_argument('--epochs', type=int, default=1, metavar='N',
                        help='number of epochs to train (default: 14)')
    parser.add_argument('--lr', type=float, default=1.0, metavar='LR',
                        help='learning rate (default: 1.0)')
    parser.add_argument('--gamma', type=float, default=0.7, metavar='M',
                        help='Learning rate step gamma (default: 0.7)')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='disables CUDA training')
    parser.add_argument('--no-mps', action='store_true', default=False,
                        help='disables macOS GPU training')
    parser.add_argument('--dry-run', action='store_true', default=False,
                        help='quickly check a single pass')
    parser.add_argument('--seed', type=int, default=1, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--log-interval', type=int, default=10, metavar='N',
                        help='how many batches to wait before logging training status')
    parser.add_argument('--save-model', action='store_true', default=False,
                        help='For Saving the current Model')
    args = parser.parse_args()

    main()