
import hydra
from omegaconf import DictConfig
@hydra.main(version_base=None, config_path='configs', config_name='config')
def train(cfg: DictConfig):
    print(f'Training with lr={cfg.learning_rate}, batch_size={cfg.batch_size}, epochs={cfg.num_epochs}, model={cfg.model.type}')
if __name__ == '__main__':
    train()
