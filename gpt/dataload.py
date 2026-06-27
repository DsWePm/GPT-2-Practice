import os

class DataLoader:
    def __init__(self, config):
        cache_dir = config['cache_dir']
        os.environ["HF_HOME"] = cache_dir

        from datasets import load_dataset, DatasetDict
        ds = load_dataset(
            "Tongjilibo/THUCNews",
            cache_dir=cache_dir
        )
        train_temp = ds["train"].train_test_split(
            test_size=1 - config['train_ratio'],
            seed=config['seed']
        )

        val_test = train_temp["test"].train_test_split(
            test_size=config['test_ratio'] / (config['val_ratio'] + config['test_ratio']),
            seed=config['seed']
        )

        self.dataset = DatasetDict({
            "train": train_temp["train"],
            "validation": val_test["train"],
            "test": val_test["test"],
        })

        print(self.dataset['train'][0])

