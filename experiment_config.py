from pathlib import Path


class Configuration(object):
    def __init__(self) -> None:

        # Working directory
        self.WORKDIR = Path(".")
        self.RESOURCES = self.WORKDIR / "resources"
        # Starting weights for the I3D model
        self.MODEL_RGB_I3D = (
            self.RESOURCES / "model_rgb.pth"
        )
        
        # Data parameters
        # Path to the nodule blocks folder provided for the LUNA25 training data.
        # Use environment variable DATADIR if set, otherwise use default path
        import os
        datadir_env = os.environ.get('DATADIR')
        if datadir_env:
            self.DATADIR = Path(datadir_env)
        else:
            self.DATADIR = Path("/home/ubuntu/training/luna25_nodule_blocks/luna25_nodule_blocks")

        # Path to the folder containing the CSVs for training, validation and test.
        self.CSV_DIR = Path(".")  # Current directory
        # We provide an NLST dataset CSV, split into training (70%), validation (15%), and test (15%) sets
        self.CSV_DIR_TRAIN = self.CSV_DIR / "train.csv" # Path to the training CSV
        self.CSV_DIR_VALID = self.CSV_DIR / "valid.csv" # Path to the validation CSV
        self.CSV_DIR_TEST = self.CSV_DIR / "test.csv"   # Path to the test CSV

        # Results will be saved in the results directory
        self.EXPERIMENT_DIR = Path("results")
        if not self.EXPERIMENT_DIR.exists():
            self.EXPERIMENT_DIR.mkdir(parents=True)
            
        self.EXPERIMENT_NAME = "LUNA25-baseline"
        self.MODE = "3D" # 2D or 3D

        # Training parameters
        self.SEED = 2025
        self.NUM_WORKERS = 0
        self.SIZE_MM = 50
        self.SIZE_PX = 64
        self.BATCH_SIZE = 32
        self.ROTATION = ((-20, 20), (-20, 20), (-20, 20))
        self.TRANSLATION = True
        self.EPOCHS = 10
        self.PATIENCE = 20
        self.PATCH_SIZE = [64, 128, 128]
        self.LEARNING_RATE = 1e-4
        self.WEIGHT_DECAY = 5e-4


config = Configuration()
