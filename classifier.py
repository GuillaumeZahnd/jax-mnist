import jax
from jax import numpy as jnp
from jax import random
from flax.training.train_state import TrainState
from flax import linen as nn
import optax
from torch.utils.data import DataLoader
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm


class Model(nn.Module):
    number_of_classes: int

    def setup(self):
        self.conv_1 = nn.Conv(features=32, kernel_size=(3, 3))
        self.conv_2 = nn.Conv(features=64, kernel_size=(3, 3))
        self.dense_1 = nn.Dense(features=256)
        self.dense_2 = nn.Dense(features=self.number_of_classes)

    @nn.compact
    def __call__(self, x):
        x = self.conv_1(x)
        x = nn.relu(x)
        x = nn.avg_pool(x, window_shape=(2, 2), strides=(2, 2))
        x = self.conv_2(x)
        x = nn.relu(x)
        x = nn.avg_pool(x, window_shape=(2, 2), strides=(2, 2))
        x = x.reshape((x.shape[0], -1))
        x = self.dense_1(x)
        x = nn.relu(x)
        x = self.dense_2(x)
        return x


def train_epoch(state: TrainState, samples: jnp.ndarray, labels: jnp.ndarray, number_of_classes: int):
    gradients, metrics, predictions = apply_model(state, samples, labels, number_of_classes)
    state = update_model(state=state, gradients=gradients)
    return state, metrics, predictions


#@jax.jit
def apply_model(state: TrainState, samples: jnp.ndarray, labels: jnp.ndarray, number_of_classes: int):

    def loss_fn(params):
        logits = state.apply_fn({'params': params}, samples)
        labels_one_hot = jax.nn.one_hot(labels, num_classes=number_of_classes)
        loss = jnp.mean(optax.losses.softmax_cross_entropy(logits=logits, labels=labels_one_hot))
        return loss, logits

    gradient_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, logits), gradients = gradient_fn(state.params)
    predictions = jnp.argmax(logits, axis=1)
    accuracy = jnp.mean(jnp.argmax(logits, -1) == labels)
    metrics = {"loss": loss, "accuracy": accuracy}
    return gradients, metrics, predictions


@jax.jit
def update_model(state, gradients):
  return state.apply_gradients(grads=gradients)


def plot_predictions(samples, labels, predictions):

    sqrt_number_of_examples = 8
    assert samples.shape[0] >= sqrt_number_of_examples
    fig, ax = plt.subplots(sqrt_number_of_examples, sqrt_number_of_examples)
    fig.set_dpi(300)
    fig.set_size_inches(16, 20, forward=True)

    for i in range(sqrt_number_of_examples):
        for j in range(sqrt_number_of_examples):
            index = sqrt_number_of_examples*i + j
            color = "forestgreen" if jnp.asarray(labels[index]) == predictions[index] else "crimson"
            axx = ax[i, j]
            fig.sca(axx)
            plt.imshow(samples[index, 0, :, :], cmap="gray")
            plt.title("{}\n{}".format(class_names[labels[index]], class_names[predictions[index]]), color=color)

    [axx.set_xticks([]) for axx in ax.ravel()]
    [axx.set_yticks([]) for axx in ax.ravel()]
    plt.tight_layout()
    plt.savefig("predictions.png")
    plt.close()


def plot_loss_and_accuracy(training_loss, training_accuracy, testing_loss, testing_accuracy):

    fig, ax = plt.subplots(1, 2)
    fig.set_dpi(300)
    fig.set_size_inches(16, 6, forward=True)

    axx = ax[0]
    fig.sca(axx)
    plt.plot(training_loss, color="crimson", label="Training")
    plt.plot(testing_loss, color="steelblue", label="Testing")
    plt.legend()
    plt.xlabel("Epochs")
    plt.xlabel("Loss")
    plt.title("Loss")

    axx = ax[1]
    fig.sca(axx)
    plt.plot(training_accuracy, color="crimson", label="Training")
    plt.plot(testing_accuracy, color="steelblue", label="Testing")
    plt.legend()
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.title("Accuracy")

    plt.tight_layout()
    plt.savefig("loss_and_accuracy.png")
    plt.close()


if __name__ == "__main__":

    dataset_path = "/home/guillaume/DATASETS/FashionMNIST/"
    max_epochs = 10
    learning_rate = 0.01
    momentum = 0.9
    random_seed = 421
    batch_size = 256
    data_shape = (batch_size, 28, 28, 1)
    number_of_classes = 10
    class_names = [
        'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

    dataset_train = FashionMNIST(
        root=dataset_path,
        train=True,
        download=True,
        transform=ToTensor())

    dataset_test = FashionMNIST(
        root=dataset_path,
        train=False,
        download=True,
        transform=ToTensor())

    dataloader_train = DataLoader(dataset_train, batch_size=batch_size, drop_last=True, shuffle=True)
    dataloader_test = DataLoader(dataset_test, batch_size=batch_size, drop_last=True, shuffle=False)

    model = Model(number_of_classes=number_of_classes)

    rng = jax.random.PRNGKey(random_seed)
    dummy_input = jnp.ones(shape=data_shape)
    variables = model.init(rng, dummy_input)
    optimizer = optax.adam(learning_rate=learning_rate)

    state = TrainState.create(apply_fn=model.apply, tx=optimizer,  params=variables['params'])

    training_loss = np.zeros(max_epochs)
    training_accuracy = np.zeros(max_epochs)
    testing_loss = np.zeros(max_epochs)
    testing_accuracy = np.zeros(max_epochs)

    for epoch in range(max_epochs):

        loss = []
        accuracy = []
        for samples, labels in tqdm(dataloader_train):
            state, metrics, _ = train_epoch(
                state=state,
                samples=jnp.asarray(samples.permute(0, 2, 3, 1)),
                labels=jnp.asarray(labels),
                number_of_classes=number_of_classes)
            loss.append(metrics['loss'])
            accuracy.append(metrics['accuracy'])
        training_loss[epoch] = np.mean(loss)
        training_accuracy[epoch] = np.mean(accuracy)
        print("Training | Epoch: {} | Loss: {:.3f} | Accuracy: {:.3f}".format(epoch, np.mean(loss), np.mean(accuracy)))

        loss = []
        accuracy = []
        for samples, labels in tqdm(dataloader_test):
            _, metrics, predictions = apply_model(
                state=state,
                samples=jnp.asarray(samples.permute(0, 2, 3, 1)),
                labels=jnp.asarray(labels),
                number_of_classes=number_of_classes)
            loss.append(metrics['loss'])
            accuracy.append(metrics['accuracy'])
        testing_loss[epoch] = np.mean(loss)
        testing_accuracy[epoch] = np.mean(accuracy)
        print("Testing | Epoch: {} | Loss: {:.3f} | Accuracy: {:.3f}".format(epoch, np.mean(loss), np.mean(accuracy)))

    plot_predictions(samples, labels, predictions)
    plot_loss_and_accuracy(training_loss, training_accuracy, testing_loss, testing_accuracy)
