from torch.utils.data import Dataset


class MockDataset(Dataset):
    def __init__(self, length: int = 32):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        return {
            "scene_name": f"mock_scene_{idx}",
            "featurized_sensor_pointcloud": {},
            "lang_data": {"text_caption": "the small red cube on the table"},
        }

