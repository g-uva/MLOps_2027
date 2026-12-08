
import argparse

def train_model(learning_rate, batch_size, num_epochs):
    print(f'Training configuration: lr={learning_rate}, batch_size={batch_size}, epochs={num_epochs}')
    print('Configuration demonstration only; no model is trained by this script.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a simple neural network: configuration example')
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_epochs', type=int, default=10)
    args = parser.parse_args()
    train_model(args.learning_rate, args.batch_size, args.num_epochs)
